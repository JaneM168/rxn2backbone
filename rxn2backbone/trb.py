"""Recover the catalytic positions from RFdiffusion2's own output metadata.

This is the one file the job bundle could not generate. The scaffolding model
chooses where the catalytic residues go -- that is the point of the atom-level
hand-off, since inferring sequence indices scores above supplying them -- so
the positions exist only after it has run, and until now `screen.py` asked the
operator to write them out by hand.

They do not need to be written by hand. RFdiffusion2 saves a `.trb` beside
every design, and `rf_diffusion/contigs.py::get_mappings()` puts the mapping
in it:

    con_ref_pdb_idx   [(chain, resi), ...] in the INPUT motif's numbering
    con_hal_pdb_idx   [(chain, resi), ...] in the OUTPUT design's numbering
    con_ref_idx0      the same, zero-based and flat
    con_hal_idx0      the same, zero-based and flat

The two pdb_idx lists are parallel, which is what makes this exact: our own
`write_motif_pdb()` writes group *i* as chain A residue *i+1*, so a reference
residue number is a motif group index and the paired hallucinated entry is
where that group landed.

One subtlety worth knowing, from `run_inference.py`: with
`inference.contig_as_guidepost` -- the mode an atomized motif uses --
`con_hal_pdb_idx` is overwritten with the *inferred* guidepost locations and
the original is kept as `con_hal_pdb_idx_literal`. The comment in the source
says the inferred one "is probably what downstream applications want", and it
is: it says where the residues actually ended up. This module uses it and
falls back to `_literal` only if it is absent.

A `.trb` is a Python pickle, so reading one executes whatever it contains.
That is RFdiffusion2's choice of format, not ours. Read them only from runs
you launched.
"""

from __future__ import annotations

import glob
import json
import os
import pickle
from typing import Any, Iterable, Sequence

from .pdb import CatalyticPosition
from .types import AtomConstraintSet

TRB_KEYS = ("con_hal_pdb_idx", "con_hal_pdb_idx_literal")
REF_KEYS = ("con_ref_pdb_idx", "con_ref_pdb_idx_literal")


class TrbError(ValueError):
    """A .trb could not be read, or lacks the contig mapping."""


def read_trb(path: str) -> dict[str, Any]:
    """Load one `.trb`. This unpickles -- see the module docstring."""
    try:
        with open(path, "rb") as fh:
            trb = pickle.load(fh)
    except FileNotFoundError:
        raise TrbError(f"{path}: no such file") from None
    except Exception as exc:  # pickle raises a wide variety
        raise TrbError(f"{path}: could not unpickle ({exc})") from None
    if not isinstance(trb, dict):
        raise TrbError(
            f"{path}: expected a dict, got {type(trb).__name__}. RFdiffusion2 "
            "writes a dict of contig mappings here."
        )
    return trb


def _as_pairs(value: Any, *, label: str, path: str) -> list[CatalyticPosition]:
    """Coerce a pdb_idx list to [(chain, resseq)], numpy or not."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, (list, tuple)):
        raise TrbError(f"{path}: {label} is {type(value).__name__}, expected a list")
    pairs: list[CatalyticPosition] = []
    for item in value:
        if hasattr(item, "tolist"):
            item = item.tolist()
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise TrbError(
                f"{path}: {label} holds {item!r}; expected (chain, residue number) pairs"
            )
        chain, resi = item
        pairs.append((str(chain), int(resi)))
    return pairs


def _pick(trb: dict[str, Any], keys: Sequence[str], path: str) -> list[CatalyticPosition]:
    for key in keys:
        if key in trb:
            return _as_pairs(trb[key], label=key, path=path)
    raise TrbError(
        f"{path}: none of {', '.join(keys)} present. Keys found: "
        f"{', '.join(sorted(k for k in trb if isinstance(k, str))[:12])}. "
        "RFdiffusion2 writes these only when a contig map was used -- an "
        "unconstrained run has no motif to map."
    )


def positions_from_trb(
    trb: dict[str, Any], constraint_set: AtomConstraintSet, *, path: str = "<trb>"
) -> list[CatalyticPosition]:
    """Where each motif group ended up, in motif order.

    Ordered by the reference residue number, because `write_motif_pdb()`
    numbers group *i* as residue *i+1* -- so reference residue 1 is the first
    group, and the result lines up with `expected_residues()` and with the
    order `screen.py` expects.
    """
    hal = _pick(trb, TRB_KEYS, path)
    ref = _pick(trb, REF_KEYS, path)
    if len(hal) != len(ref):
        raise TrbError(
            f"{path}: {len(ref)} reference positions but {len(hal)} design "
            "positions; the two lists are written in parallel and should match"
        )

    by_group: dict[int, CatalyticPosition] = {}
    for (_, ref_resi), hal_pair in zip(ref, hal):
        by_group.setdefault(ref_resi, hal_pair)

    expected = len(constraint_set.groups)
    missing = [i for i in range(1, expected + 1) if i not in by_group]
    if missing:
        raise TrbError(
            f"{path}: the constraint set has {expected} groups but the mapping "
            f"covers reference residues {sorted(by_group)}; nothing for "
            f"{missing}. Was this design run against a different motif?"
        )
    return [by_group[i] for i in range(1, expected + 1)]


def positions_from_directory(
    directory: str, constraint_set: AtomConstraintSet, *, pattern: str = "*.trb"
) -> tuple[dict[str, list[CatalyticPosition]], dict[str, str]]:
    """Read every `.trb` in a directory. Returns (positions, problems).

    Problems are collected rather than raised: one malformed design out of a
    hundred should not stop the other ninety-nine from being screened, and
    `screen.py` already reports what it skipped and why.
    """
    positions: dict[str, list[CatalyticPosition]] = {}
    problems: dict[str, str] = {}
    paths = sorted(glob.glob(os.path.join(directory, pattern)))
    if not paths:
        raise TrbError(
            f"no files matching {pattern!r} in {directory}. RFdiffusion2 writes "
            "one .trb beside each design unless inference.write_trb is off, in "
            "which case the positions are not recoverable and have to be "
            "written by hand."
        )
    for path in paths:
        design_id = os.path.splitext(os.path.basename(path))[0]
        try:
            positions[design_id] = positions_from_trb(
                read_trb(path), constraint_set, path=path
            )
        except TrbError as exc:
            problems[design_id] = str(exc)
    return positions, problems


def write_positions_file(
    directory: str,
    constraint_set: AtomConstraintSet,
    out_path: str,
    *,
    pattern: str = "*.trb",
) -> tuple[int, dict[str, str]]:
    """Write `catalytic_positions.json` for a directory of designs."""
    positions, problems = positions_from_directory(
        directory, constraint_set, pattern=pattern
    )
    if not positions:
        raise TrbError(
            f"none of the {len(problems)} .trb files in {directory} yielded a "
            f"mapping. First problem: {next(iter(problems.values()))}"
        )
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(
            {k: [list(p) for p in v] for k, v in sorted(positions.items())},
            fh,
            indent=2,
        )
    return len(positions), problems
