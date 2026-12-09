"""The objects handed between stages.

Validation here is not decoration. Each check corresponds to a failure mode
that is otherwise discovered months downstream in a wet lab:

  * a saddle point with the wrong number of imaginary modes is not a saddle
    point, and one whose IRC was never run may connect a different reaction;
  * a constraint set with no product margin optimises k_cat/K_M, which a
    dead-end complex satisfies perfectly well;
  * rotamers and sequence indices score *below* letting the model infer them,
    so supplying them is a warning, not a convenience.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Sequence

Vec3 = tuple[float, float, float]


class Role(str, Enum):
    BASE = "base"
    ACID = "acid"
    NUCLEOPHILE = "nucleophile"
    DONOR = "donor"
    METAL_LIGAND = "metal_ligand"
    DIPOLE = "dipole"


class Metal(str, Enum):
    ZN = "ZN"
    MG = "MG"
    MN = "MN"
    FE = "FE"
    CU = "CU"
    NI = "NI"


class DeprecatedFieldWarning(UserWarning):
    """Raised when a constraint set carries residue-level fields.

    Supplying rotamers and sequence indices measures *worse* than letting an
    atom-level model infer them, even when the supplied values are the native
    ones taken from the real enzyme.
    """


@dataclass(frozen=True)
class ConstraintAtom:
    name: str
    xyz: Vec3
    tolerance: float = 1.0

    def __post_init__(self) -> None:
        if self.tolerance <= 0:
            raise ValueError(f"{self.name}: tolerance must be positive")
        if len(self.xyz) != 3:
            raise ValueError(f"{self.name}: xyz must have 3 components")


@dataclass
class Group:
    """One catalytic functional group, given as atoms rather than a residue."""

    residue: str
    atoms: list[ConstraintAtom]
    role: Role
    pka_target: float | None = None
    # Ligand atom this group is covalently bonded to, for a covalent
    # mechanism: the model has to know these atoms are bonded, not just close.
    covalent_to: str | None = None

    def __post_init__(self) -> None:
        self.residue = self.residue.upper()
        if not self.atoms:
            raise ValueError(f"{self.residue}: a group needs at least one atom")
        if isinstance(self.role, str):
            self.role = Role(self.role)
        if self.role in (Role.BASE, Role.ACID) and self.pka_target is None:
            raise ValueError(
                f"{self.residue} has role {self.role.value} but no pka_target. "
                "A base without a target pKa gives stage 4 nothing to score, "
                "which is how the design/scaffold loop stays open."
            )
        if self.covalent_to is not None and self.role is not Role.NUCLEOPHILE:
            raise ValueError(
                f"{self.residue} is covalently bonded to {self.covalent_to} but "
                f"has role {self.role.value}. The residue that forms the covalent "
                "intermediate is the nucleophile; a base or an oxyanion hole "
                "stabilises it without being bonded to it."
            )

    @property
    def atom_names(self) -> list[str]:
        return [a.name for a in self.atoms]


@dataclass
class Ligand:
    """Transition-state geometry handed over as ligand context."""

    name: str
    atoms: list[ConstraintAtom]
    partial: bool = True
    rasa: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.atoms:
            raise ValueError("ligand needs at least one atom")
        known = {a.name for a in self.atoms}
        for atom_name, value in self.rasa.items():
            if atom_name not in known:
                raise ValueError(f"rasa references unknown ligand atom {atom_name!r}")
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"rasa[{atom_name}] = {value}; must lie in [0, 1]")


@dataclass
class TSRecord:
    """Stage 01 output. Durable: cache this forever, it is chemistry."""

    mechanism_id: str
    step_index: int
    rate_determining: bool
    geometry: list[tuple[str, Vec3]]
    imaginary_modes: int
    irc_verified: bool
    delta_mu: Vec3
    geom_uncertainty: float
    barrier: float
    barrier_error: float
    bond_orders: dict[str, float] = field(default_factory=dict)
    method: str = "unspecified"

    def validate(self) -> None:
        if self.imaginary_modes != 1:
            raise ValueError(
                f"{self.mechanism_id} step {self.step_index}: "
                f"{self.imaginary_modes} imaginary modes. A first-order saddle "
                "point has exactly one; anything else is a different "
                "stationary point."
            )
        if not self.irc_verified:
            raise ValueError(
                f"{self.mechanism_id} step {self.step_index}: IRC not verified. "
                "Without it this may be a clean saddle point for a reaction you "
                "were not running."
            )
        if self.geom_uncertainty <= 0:
            raise ValueError(
                "geom_uncertainty must be positive -- carry the functional "
                "spread as a number, not as noise."
            )
        if not self.geometry:
            raise ValueError("TS record has no geometry")


# The coordination window, in one place. `validate()` enforces it on the
# theozyme going out and the stage-04 filters enforce it on the prediction
# coming back; two numbers in two files would drift.
METAL_COORD_MIN = 1.7
METAL_COORD_MAX = 2.6

# A covalent link between a catalytic residue and the ligand. Any mechanism
# that goes through a covalent intermediate has one at its rate-determining
# transition state -- an acyl-enzyme, a Schiff base -- and at 1.3 A it would
# otherwise read as the worst clash in the structure.
#
# The window is wider than a formed bond on purpose. Stage 01 hands us a
# saddle point, and at the saddle point the bond is half made: a thioester
# S-C that settles at 1.8 A sits near 2.0-2.5 A at the transition state for
# its own formation. Judging a TS by the length of a completed bond would
# reject the very geometry the pipeline exists to design against -- the
# worked cysteine triad has its Cys SG 2.03 A from the carbonyl carbon.
COVALENT_BOND_MIN = 1.2
COVALENT_BOND_MAX = 2.6


@dataclass
class AtomConstraintSet:
    """Stage 03 output: the hand-off object. Disposable, regenerate per model."""

    mechanism_id: str
    theozyme_id: str
    groups: list[Group]
    ligand: Ligand
    product_margin_min: float
    ddg_ceiling: float | None = None
    ori: Vec3 | None = None
    metal: Metal | None = None
    metal_xyz: Vec3 | None = None
    # Deprecated: measured to perform worse than inference, even at native values.
    rotamer: dict[str, list[float]] | None = None
    frame: dict[str, list[Vec3]] | None = None
    sequence_index: dict[str, int] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.metal, str):
            self.metal = Metal(self.metal)

    @property
    def residue_islands(self) -> int:
        """Contiguous catalytic segments, the published difficulty proxy.

        Without sequence indices -- the normal case, since we deliberately do
        not supply them -- every group is its own island.
        """
        if not self.sequence_index:
            return len(self.groups)
        positions = sorted(self.sequence_index.values())
        islands = 1
        for prev, cur in zip(positions, positions[1:]):
            if cur - prev > 1:
                islands += 1
        return islands

    @property
    def constraint_atom_count(self) -> int:
        return sum(len(g.atoms) for g in self.groups)

    @property
    def covalent_pairs(self) -> frozenset[tuple[str, str]]:
        """(protein atom name, ligand atom name) pairs that are bonded.

        Names, not positions, because the residue index is the model's to
        choose. Two groups of the same residue type bonded to different
        ligand atoms would over-exclude; that has not come up, and the
        alternative is pretending to know an index we deliberately do not
        supply.
        """
        return frozenset(
            (g.atoms[0].name, g.covalent_to)
            for g in self.groups
            if g.covalent_to is not None
        )

    @property
    def coordination_number(self) -> int:
        """How many groups are expected to coordinate the metal."""
        return sum(1 for g in self.groups if g.role is Role.METAL_LIGAND)

    @property
    def coordinating_atom_names(self) -> frozenset[str]:
        """Atom names that may coordinate the metal, across all such groups.

        Names, not positions: two HIS groups contribute the same names, so a
        predicted atom cannot be attributed to one group or the other. The
        check that survives this -- and the one that matters -- is over the
        coordination sphere as a whole.
        """
        return frozenset(
            a.name
            for g in self.groups
            if g.role is Role.METAL_LIGAND
            for a in g.atoms
        )

    def validate(self) -> None:
        if not self.groups:
            raise ValueError("constraint set has no catalytic groups")
        if self.product_margin_min <= 0:
            raise ValueError(
                "product_margin_min must be positive. It is the only place "
                "turnover is represented; without it the pipeline optimises "
                "k_cat/K_M, which a dead-end complex satisfies."
            )
        metal_ligands = [g for g in self.groups if g.role is Role.METAL_LIGAND]
        if metal_ligands and self.metal is None:
            raise ValueError(
                f"{len(metal_ligands)} metal_ligand group(s) but no metal set"
            )
        if self.metal is not None and self.metal_xyz is None:
            raise ValueError(
                f"metal {self.metal.value} has no metal_xyz. The metal's position "
                "is part of the theozyme geometry and cannot be guessed from the "
                "motif centroid -- that would silently move it off its "
                "coordination sphere."
            )
        if self.metal is not None and self.metal_xyz is not None and metal_ligands:
            for group in metal_ligands:
                closest = min(
                    sum((a.xyz[i] - self.metal_xyz[i]) ** 2 for i in range(3)) ** 0.5
                    for a in group.atoms
                )
                if not METAL_COORD_MIN <= closest <= METAL_COORD_MAX:
                    raise ValueError(
                        f"{group.residue} coordinates {self.metal.value} at "
                        f"{closest:.2f} A; expected {METAL_COORD_MIN}-"
                        f"{METAL_COORD_MAX} A. The theozyme geometry is wrong, "
                        "not the scaffolding problem."
                    )
        ligand_xyz = {a.name: a.xyz for a in self.ligand.atoms}
        for group in self.groups:
            if group.covalent_to is None:
                continue
            if group.covalent_to not in ligand_xyz:
                raise ValueError(
                    f"{group.residue} is covalently bonded to ligand atom "
                    f"{group.covalent_to!r}, which the ligand does not have "
                    f"(it has {', '.join(sorted(ligand_xyz))}). A covalent link "
                    "to an atom that is not there would be dropped silently."
                )
            tip = group.atoms[0]
            partner = ligand_xyz[group.covalent_to]
            length = sum((tip.xyz[i] - partner[i]) ** 2 for i in range(3)) ** 0.5
            if not COVALENT_BOND_MIN <= length <= COVALENT_BOND_MAX:
                raise ValueError(
                    f"{group.residue} {tip.name}-{group.covalent_to} is "
                    f"{length:.2f} A, outside {COVALENT_BOND_MIN}-"
                    f"{COVALENT_BOND_MAX} A. A covalent link at that distance "
                    "is either not a bond or an atom clash."
                )
        for name in ("rotamer", "frame", "sequence_index"):
            if getattr(self, name) is not None:
                warnings.warn(
                    f"{name!r} is set. Atom-level models infer rotamers and "
                    "sequence indices, and inference scores above supplying "
                    "the native values. Sending this narrows the search.",
                    DeprecatedFieldWarning,
                    stacklevel=2,
                )


@dataclass
class Step:
    name: str
    breaking: list[tuple[str, str]] = field(default_factory=list)
    forming: list[tuple[str, str]] = field(default_factory=list)
    charge_develops: str | None = None


@dataclass
class Mechanism:
    id: str
    name: str
    steps: list[Step]
    rate_determining_index: int
    notes: str = ""

    @property
    def concerted(self) -> bool:
        return len(self.steps) == 1

    @property
    def has_intermediate(self) -> bool:
        return len(self.steps) > 1

    def validate(self) -> None:
        if not self.steps:
            raise ValueError(f"{self.id}: mechanism has no steps")
        if not 0 <= self.rate_determining_index < len(self.steps):
            raise ValueError(
                f"{self.id}: rate_determining_index {self.rate_determining_index} "
                f"out of range for {len(self.steps)} steps"
            )


@dataclass
class Design:
    """Stage 04 output: one candidate, with the coordinates needed to judge it."""

    design_id: str
    mechanism_id: str
    sequence: str
    catalytic_atoms: dict[str, Vec3]
    catalytic_backbone: dict[str, Vec3]
    predicted_atoms: dict[str, Vec3] = field(default_factory=dict)
    predicted_backbone: dict[str, Vec3] = field(default_factory=dict)
    ligand_atoms: dict[str, Vec3] = field(default_factory=dict)
    protein_atoms: dict[str, Vec3] = field(default_factory=dict)
    # Where the metal ended up in the prediction, if the theozyme has one.
    predicted_metal: Vec3 | None = None


def _encode(obj: Any) -> Any:
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, tuple):
        return list(obj)
    raise TypeError(f"cannot serialise {type(obj).__name__}")


def to_json(obj: Any, *, indent: int | None = 2) -> str:
    return json.dumps(asdict(obj), default=_encode, indent=indent, sort_keys=True)


def constraint_set_from_dict(data: dict[str, Any]) -> AtomConstraintSet:
    groups = [
        Group(
            residue=g["residue"],
            atoms=[
                ConstraintAtom(a["name"], tuple(a["xyz"]), a.get("tolerance", 1.0))
                for a in g["atoms"]
            ],
            role=Role(g["role"]),
            pka_target=g.get("pka_target"),
            covalent_to=g.get("covalent_to"),
        )
        for g in data["groups"]
    ]
    lig = data["ligand"]
    ligand = Ligand(
        name=lig["name"],
        atoms=[
            ConstraintAtom(a["name"], tuple(a["xyz"]), a.get("tolerance", 1.0))
            for a in lig["atoms"]
        ],
        partial=lig.get("partial", True),
        rasa=lig.get("rasa", {}),
    )
    return AtomConstraintSet(
        mechanism_id=data["mechanism_id"],
        theozyme_id=data["theozyme_id"],
        groups=groups,
        ligand=ligand,
        product_margin_min=data["product_margin_min"],
        ddg_ceiling=data.get("ddg_ceiling"),
        ori=tuple(data["ori"]) if data.get("ori") else None,
        metal=Metal(data["metal"]) if data.get("metal") else None,
        metal_xyz=tuple(data["metal_xyz"]) if data.get("metal_xyz") else None,
    )
