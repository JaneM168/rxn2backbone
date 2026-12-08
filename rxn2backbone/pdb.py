"""Read PDB files back into the objects the filters need.

This is the return path. A scaffolding model emits backbones, a sequence
designer emits sequences, a structure predictor emits predicted structures --
all as PDB files -- and none of it can be screened until it is back in terms
of `Design`.

Column positions follow the PDB format spec rather than whitespace splitting,
because atom names and residue names collide with spaces in real files (an
atom named "CA  " and a residue named "CA" are different things, and a
four-character atom name starts one column earlier).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .types import AtomConstraintSet, Design, Role, Vec3

CatalyticPosition = tuple[str, int]  # (chain, residue sequence number)
BACKBONE = ("N", "CA", "C")


class PDBError(ValueError):
    """A PDB file could not be read, or lacks what the filters need."""


@dataclass(frozen=True)
class PDBAtom:
    record: str
    serial: int
    name: str
    resname: str
    chain: str
    resseq: int
    xyz: Vec3
    element: str

    @property
    def key(self) -> str:
        return f"{self.resname}{self.resseq}:{self.name}"

    @property
    def position(self) -> CatalyticPosition:
        return (self.chain, self.resseq)


def parse_pdb(text: str) -> list[PDBAtom]:
    """Parse ATOM and HETATM records. Other records are ignored."""
    atoms: list[PDBAtom] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        record = line[:6].strip()
        if record not in ("ATOM", "HETATM"):
            continue
        if len(line) < 54:
            raise PDBError(f"line {lineno}: truncated coordinate record")
        try:
            atoms.append(
                PDBAtom(
                    record=record,
                    serial=int(line[6:11]),
                    name=line[12:16].strip(),
                    resname=line[17:20].strip(),
                    chain=line[21:22].strip() or "A",
                    resseq=int(line[22:26]),
                    xyz=(float(line[30:38]), float(line[38:46]), float(line[46:54])),
                    element=(line[76:78].strip() or line[12:16].strip()[:1]).upper(),
                )
            )
        except ValueError as exc:
            raise PDBError(f"line {lineno}: {exc}") from None
    if not atoms:
        raise PDBError("no ATOM or HETATM records found")
    return atoms


def read_pdb(path: str) -> list[PDBAtom]:
    with open(path, encoding="utf-8", errors="replace") as fh:
        return parse_pdb(fh.read())


def _select(
    atoms: Sequence[PDBAtom],
    positions: Iterable[CatalyticPosition],
    *,
    measure_backbone_at: Iterable[CatalyticPosition] = (),
) -> tuple[dict[str, Vec3], dict[str, Vec3]]:
    """Split the named residues into (measured atoms, atoms to fit on).

    Normally the sidechain is what we measure and N/CA/C is what we fit on.
    A dipole group inverts that: its backbone atoms *are* the functional
    element -- an oxyanion hole formed by the local helix dipole has no
    sidechain to speak of -- so for those positions the backbone is measured
    and kept out of the fit, which is what makes the measurement mean
    anything. Its placement is then scored against the frame set by the
    sidechain-bearing residues, which is the thing that has to be right.
    """
    wanted = set(positions)
    measured_backbone = {tuple(p) for p in measure_backbone_at}
    heavy: dict[str, Vec3] = {}
    backbone: dict[str, Vec3] = {}
    for atom in atoms:
        if atom.position not in wanted or atom.element == "H":
            continue
        label = f"{atom.chain}{atom.resseq}:{atom.name}"
        if atom.name in BACKBONE and atom.position not in measured_backbone:
            backbone[label] = atom.xyz
        else:
            heavy[label] = atom.xyz
    return heavy, backbone


def design_from_pdbs(
    *,
    design_id: str,
    mechanism_id: str,
    design_pdb: str,
    prediction_pdb: str,
    catalytic_positions: Sequence[CatalyticPosition],
    dipole_positions: Sequence[CatalyticPosition] = (),
    ligand_resnames: Sequence[str] = (),
    metal_resname: str | None = None,
    sequence: str = "",
) -> Design:
    """Build a `Design` from a designed structure and its prediction.

    `catalytic_positions` names where the catalytic residues ended up. We do
    not supply those positions to the model -- it chooses them -- so they come
    back from its output metadata and have to be passed in here.

    `dipole_positions` is the subset of those positions holding a dipole
    group, whose N/CA/C are measured rather than fitted on. They must also
    appear in `catalytic_positions`.

    `metal_resname` names the metal's HETATM residue, e.g. "ZN". It is read
    out of the prediction and kept as `predicted_metal`, and included in the
    ligand atoms so the clash check sees it. Without it the metal is invisible
    to every filter: it is neither a catalytic residue nor part of the ligand
    the transition state came from, so a design can pass with the metal
    nowhere near its coordination sphere.

    The two files must use the same numbering for the catalytic residues,
    which is the normal case when the prediction is folded from the designed
    sequence.
    """
    stray = {tuple(p) for p in dipole_positions} - {tuple(p) for p in catalytic_positions}
    if stray:
        raise PDBError(
            f"{design_id}: dipole positions {sorted(stray)} are not among the "
            "catalytic positions; a dipole group is a catalytic position whose "
            "backbone is measured, not a separate list"
        )

    design_atoms = parse_pdb(design_pdb)
    predicted_atoms = parse_pdb(prediction_pdb)

    cat, cat_bb = _select(
        design_atoms, catalytic_positions, measure_backbone_at=dipole_positions
    )
    pred, pred_bb = _select(
        predicted_atoms, catalytic_positions, measure_backbone_at=dipole_positions
    )

    if not cat:
        raise PDBError(
            f"{design_id}: no measurable atoms at {list(catalytic_positions)} in "
            "the design. Check the chain and residue numbers from the model's "
            "output."
        )
    shared = set(cat) & set(pred)
    if not shared:
        raise PDBError(
            f"{design_id}: design and prediction share no catalytic sidechain "
            f"atoms. Design has {sorted(cat)[:4]}..., prediction has "
            f"{sorted(pred)[:4]}... -- are they numbered the same?"
        )
    if len(set(cat_bb) & set(pred_bb)) < 3:
        detail = ""
        if dipole_positions:
            detail = (
                f" Dipole positions {sorted(tuple(p) for p in dipole_positions)} "
                "are measured, not fitted on, so their N/CA/C do not count here."
            )
        raise PDBError(
            f"{design_id}: fewer than 3 shared backbone atoms to align on "
            f"({sorted(set(cat_bb) & set(pred_bb))}).{detail}"
        )

    metal_key = metal_resname.upper() if metal_resname else None
    metal_xyz: Vec3 | None = None
    if metal_key:
        found = [
            a for a in predicted_atoms
            if a.record == "HETATM" and a.resname.upper() == metal_key
        ]
        if len(found) > 1:
            raise PDBError(
                f"{design_id}: {len(found)} {metal_key} atoms in the prediction "
                f"at {[a.position for a in found]}; the theozyme has one metal, "
                "so there is no way to tell which site was meant"
            )
        if found:
            metal_xyz = found[0].xyz

    ligand_set = {r.upper() for r in ligand_resnames}
    if ligand_set and metal_key:
        ligand_set.add(metal_key)
    ligand = {
        a.key: a.xyz
        for a in predicted_atoms
        if a.record == "HETATM" and (not ligand_set or a.resname.upper() in ligand_set)
    }
    protein = {
        f"{a.chain}{a.resseq}:{a.name}": a.xyz
        for a in predicted_atoms
        if a.record == "ATOM" and a.element != "H"
    }

    return Design(
        design_id=design_id,
        mechanism_id=mechanism_id,
        sequence=sequence,
        catalytic_atoms=cat,
        catalytic_backbone=cat_bb,
        predicted_atoms=pred,
        predicted_backbone=pred_bb,
        ligand_atoms=ligand,
        protein_atoms=protein,
        predicted_metal=metal_xyz,
    )


def expected_residues(cs: AtomConstraintSet) -> list[str]:
    """Residue identities the model is expected to place, in motif order.

    Every group, dipole groups included. A dipole group is handed to the
    scaffolder like any other part of the motif, so leaving it out here means
    requesting an oxyanion hole and then never checking it arrived.
    """
    return [g.residue for g in cs.groups]


def dipole_flags(cs: AtomConstraintSet) -> list[bool]:
    """Which entries of `expected_residues` are dipole groups, in motif order."""
    return [g.role is Role.DIPOLE for g in cs.groups]


def split_positions(
    cs: AtomConstraintSet, catalytic_positions: Sequence[CatalyticPosition]
) -> list[CatalyticPosition]:
    """The subset of `catalytic_positions` that holds dipole groups.

    Positions are given in motif order, so the dipole ones are picked out by
    index. Pass the result as `design_from_pdbs(dipole_positions=...)`.
    """
    flags = dipole_flags(cs)
    if len(catalytic_positions) != len(flags):
        raise PDBError(
            f"{len(catalytic_positions)} positions given but the constraint set "
            f"names {len(flags)} groups; positions must be in motif order, one "
            "per group, dipole groups included"
        )
    return [tuple(p) for p, is_dipole in zip(catalytic_positions, flags) if is_dipole]


def verify_constellation(
    atoms: Sequence[PDBAtom],
    cs: AtomConstraintSet,
    catalytic_positions: Sequence[CatalyticPosition],
) -> list[str]:
    """Check the residues at the catalytic positions are the ones requested.

    Returns a list of complaints; empty means the output carries the intended
    constellation. A design can score a fine RMSD while holding the wrong
    residues if the positions were mapped incorrectly, and that failure is
    silent without this check.
    """
    by_position: dict[CatalyticPosition, str] = {}
    for atom in atoms:
        by_position.setdefault(atom.position, atom.resname.upper())

    wanted = expected_residues(cs)
    problems: list[str] = []
    if len(catalytic_positions) != len(wanted):
        problems.append(
            f"{len(catalytic_positions)} catalytic positions given but the "
            f"constraint set names {len(wanted)} groups ({', '.join(wanted)})"
        )
    for position, residue in zip(catalytic_positions, wanted):
        found = by_position.get(tuple(position))
        if found is None:
            problems.append(f"no residue at {position}")
        elif found != residue:
            problems.append(f"{position} holds {found}, expected {residue}")
    return problems
