"""Stage 04 filters: does a design hold the active site?

The in-silico success criterion follows the published definition exactly:

  1. every heavy atom of the catalytic residues within 1.5 A of the design,
     after aligning on the N, CA, C of those same residues, for at least one
     designed sequence; and
  2. no clash with the ligand, where a clash is two atoms within 1.5 A.

`CATALYTIC_RMSD_CUTOFF` and `LIGAND_CLASH_CUTOFF` are both 1.5 A and are
separate constants because they mean different things and may move apart.

A covalent link between a catalytic residue and the ligand is exempt from the
clash check. The bond is real and shorter than the cutoff, so scoring it as a
clash would reject every covalent design; `AtomConstraintSet.validate()`
checks that bond's length separately.

`product_margin` has no published threshold. It is here because nothing else
in the pipeline represents turnover, and a site that binds the transition
state beautifully also binds the product.

Metal coordination is likewise not part of the published criterion. It is here
because `AtomConstraintSet.validate()` enforces the 1.7-2.6 A window on the
theozyme going out, and without the same check coming back a design can pass
with the metal nowhere near its coordination sphere.
"""

from __future__ import annotations

from dataclasses import dataclass

from .linalg import distance, min_pair_distance, superposed_rmsd
from .types import (
    METAL_COORD_MAX,
    METAL_COORD_MIN,
    AtomConstraintSet,
    Design,
    Vec3,
)

CATALYTIC_RMSD_CUTOFF = 1.5
LIGAND_CLASH_CUTOFF = 1.5


class FilterInputError(ValueError):
    """A design is missing coordinates the filter needs."""


@dataclass
class FilterResult:
    design_id: str
    passed: bool
    catalytic_rmsd: float | None
    min_ligand_distance: float | None
    product_margin: float | None
    reasons: list[str]
    # Distances from the predicted metal to each candidate coordinating atom,
    # nearest first. None when the theozyme has no metal.
    metal_coordination: list[float] | None = None

    def __bool__(self) -> bool:
        return self.passed


def _paired(a: dict[str, Vec3], b: dict[str, Vec3], what: str) -> tuple[list[Vec3], list[Vec3]]:
    shared = sorted(set(a) & set(b))
    if not shared:
        raise FilterInputError(f"no {what} atoms shared between design and prediction")
    return [a[k] for k in shared], [b[k] for k in shared]


def catalytic_rmsd(design: Design) -> float:
    """Heavy-atom RMSD of catalytic residues, aligned on their own backbone.

    Fitting on the backbone and measuring over the sidechains is the whole
    point: it asks whether the predicted structure puts the functional atoms
    where the design intended, not whether the two structures superimpose.
    """
    if not design.predicted_atoms:
        raise FilterInputError(f"{design.design_id}: no predicted_atoms")
    if not design.catalytic_backbone or not design.predicted_backbone:
        raise FilterInputError(
            f"{design.design_id}: backbone atoms are required to align on"
        )
    mobile, reference = _paired(design.predicted_atoms, design.catalytic_atoms, "catalytic")
    fit_mobile, fit_reference = _paired(
        design.predicted_backbone, design.catalytic_backbone, "backbone"
    )
    if len(fit_mobile) < 3:
        raise FilterInputError(
            f"{design.design_id}: need at least 3 shared backbone atoms, got {len(fit_mobile)}"
        )
    return superposed_rmsd(mobile, reference, align_on=(fit_mobile, fit_reference))


def _atom_name(label: str) -> str:
    """The atom name out of a dict key like "A42:SG", "TSA1:O2" or "O2"."""
    return label.rsplit(":", 1)[-1]


def min_ligand_distance(
    design: Design, constraint_set: AtomConstraintSet | None = None
) -> float | None:
    """Closest approach between any protein atom and any ligand atom.

    Covalently bonded pairs are skipped. A covalent catalyst is bonded to the
    ligand at the transition state -- that is what makes it covalent -- and
    the bond is shorter than the clash cutoff, so counting it would fail every
    design for doing exactly what it was designed to do. Only the bonded pair
    itself is exempt; everything else around it is still measured, so a design
    that buries the ligand still fails.
    """
    if not design.ligand_atoms or not design.protein_atoms:
        return None

    bonded = constraint_set.covalent_pairs if constraint_set else frozenset()
    if not bonded:
        return min_pair_distance(
            design.protein_atoms.values(), design.ligand_atoms.values()
        )

    closest: float | None = None
    for protein_label, protein_xyz in design.protein_atoms.items():
        protein_name = _atom_name(protein_label)
        for ligand_label, ligand_xyz in design.ligand_atoms.items():
            if (protein_name, _atom_name(ligand_label)) in bonded:
                continue
            d = distance(protein_xyz, ligand_xyz)
            if closest is None or d < closest:
                closest = d
    return closest


def coordination_distances(
    design: Design, constraint_set: AtomConstraintSet
) -> list[float] | None:
    """Distances from the predicted metal to each candidate coordinating atom.

    Candidates are predicted atoms whose *name* appears in a metal_ligand
    group -- two HIS groups contribute the same names, so an atom cannot be
    attributed to one group or the other. The coordination sphere as a whole
    is what gets checked, which is also what has to be right.

    Returns None when the theozyme has no metal or the prediction has none.
    """
    if constraint_set.metal is None or design.predicted_metal is None:
        return None
    names = constraint_set.coordinating_atom_names
    if not names:
        return None
    return sorted(
        distance(xyz, design.predicted_metal)
        for label, xyz in design.predicted_atoms.items()
        if label.rsplit(":", 1)[-1] in names
    )


def screen(
    design: Design,
    constraint_set: AtomConstraintSet | None = None,
    *,
    product_margin: float | None = None,
    rmsd_cutoff: float = CATALYTIC_RMSD_CUTOFF,
    clash_cutoff: float = LIGAND_CLASH_CUTOFF,
) -> FilterResult:
    """Apply the success criteria to one design."""
    reasons: list[str] = []

    rmsd_value = catalytic_rmsd(design)
    if rmsd_value > rmsd_cutoff:
        reasons.append(
            f"catalytic heavy-atom RMSD {rmsd_value:.2f} A > {rmsd_cutoff} A"
        )

    clash = min_ligand_distance(design, constraint_set)
    if clash is not None and clash < clash_cutoff:
        reasons.append(f"ligand clash: closest contact {clash:.2f} A < {clash_cutoff} A")

    coordination = (
        coordination_distances(design, constraint_set) if constraint_set else None
    )
    if constraint_set is not None and constraint_set.metal is not None:
        expected = constraint_set.coordination_number
        if design.predicted_metal is None:
            reasons.append(
                f"no {constraint_set.metal.value} in the prediction; the "
                f"theozyme places one and {expected} group(s) coordinate it, "
                "so there is nothing to verify"
            )
        elif coordination is not None:
            in_window = [
                d for d in coordination if METAL_COORD_MIN <= d <= METAL_COORD_MAX
            ]
            too_close = [d for d in coordination if d < METAL_COORD_MIN]
            shown = ", ".join(f"{d:.2f}" for d in coordination[:4])
            if too_close:
                reasons.append(
                    f"{constraint_set.metal.value} coordination: "
                    f"{min(coordination):.2f} A < {METAL_COORD_MIN} A; that is a "
                    f"clash, not a bond (nearest: {shown} A)"
                )
            if len(in_window) < expected:
                reasons.append(
                    f"{constraint_set.metal.value} coordination: "
                    f"{len(in_window)} of {expected} ligating atoms within "
                    f"{METAL_COORD_MIN}-{METAL_COORD_MAX} A (nearest: {shown} A)"
                )

    margin_required = constraint_set.product_margin_min if constraint_set else None
    if margin_required is not None:
        if product_margin is None:
            reasons.append(
                "product margin not supplied; the constraint set requires "
                f"{margin_required} kcal/mol and nothing else in the pipeline "
                "represents turnover"
            )
        elif product_margin < margin_required:
            reasons.append(
                f"product margin {product_margin:.2f} < required "
                f"{margin_required:.2f} kcal/mol: product binds too tightly"
            )

    return FilterResult(
        design_id=design.design_id,
        passed=not reasons,
        catalytic_rmsd=rmsd_value,
        min_ligand_distance=clash,
        product_margin=product_margin,
        reasons=reasons,
        metal_coordination=coordination,
    )


def screen_all(
    designs: list[Design],
    constraint_set: AtomConstraintSet | None = None,
    **kwargs,
) -> list[FilterResult]:
    """Screen a batch, best first. The output of stage 04 is a ranked plate."""
    results = []
    for design in designs:
        try:
            results.append(screen(design, constraint_set, **kwargs))
        except FilterInputError as exc:
            results.append(
                FilterResult(
                    design_id=design.design_id,
                    passed=False,
                    catalytic_rmsd=None,
                    min_ligand_distance=None,
                    product_margin=None,
                    reasons=[str(exc)],
                    metal_coordination=None,
                )
            )
    results.sort(key=lambda r: (not r.passed, r.catalytic_rmsd is None, r.catalytic_rmsd or 0.0))
    return results


def success_rate(results: list[FilterResult]) -> float:
    if not results:
        return 0.0
    return sum(1 for r in results if r.passed) / len(results)
