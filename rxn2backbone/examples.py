"""Worked theozymes, built from idealised geometry.

These coordinates are constructed, not taken from any crystal structure. They
are laid out to respect the distances the chemistry requires -- hydrogen-bond
donors 2.6-3.2 A from the atom carrying developing charge, a nucleophile about
2.2 A from the carbon it attacks, metal-ligand nitrogens about 2.1 A from the
metal -- so that the geometry is defensible as a starting point and obviously
synthetic as a provenance claim.

The zinc case takes a `general_base` flag, because the published campaign
differed by exactly one glutamate: without it, 5 active designs in 96 and
16,000 M^-1 s^-1; with it, 11 in 96 and 53,000 M^-1 s^-1.
"""

from __future__ import annotations

from .constraints import (
    build_constraint_set,
    make_dipole_group,
    make_group,
)
from .types import AtomConstraintSet, ConstraintAtom, Ligand, Mechanism, Role, TSRecord


def _ts_ligand(name: str, atoms: dict[str, tuple[float, float, float]], rasa=None) -> Ligand:
    return Ligand(
        name=name,
        atoms=[ConstraintAtom(n, xyz, 0.5) for n, xyz in atoms.items()],
        partial=True,
        rasa=rasa or {},
    )


def cysteine_hydrolase(mechanism: Mechanism | None = None, ts_records=None) -> AtomConstraintSet:
    """Cys-His-Asn triad with a Gln oxyanion hole and a helix-dipole cue.

    The dipole group is the detail worth keeping: backbone atoms enter the
    motif as functional elements, to force a helix terminus whose dipole
    stabilises the oxyanion, not as frames for hanging a sidechain off.
    """
    groups = [
        make_group(
            "CYS",
            {"SG": (0.0, -2.20, 0.0), "CB": (0.0, -3.05, 1.45)},
            Role.NUCLEOPHILE,
        ),
        make_group(
            "HIS",
            {
                "NE2": (1.80, -3.40, 0.50),
                "CE1": (2.90, -3.00, 1.10),
                "ND1": (3.70, -3.90, 0.60),
            },
            Role.BASE,
            pka_target=7.0,
        ),
        make_group(
            "ASN",
            {
                "OD1": (5.90, -5.40, 1.20),
                "ND2": (6.30, -4.50, 2.30),
                "CG": (6.40, -5.60, 0.10),
            },
            Role.DONOR,
        ),
        make_group(
            "GLN",
            {
                "OE1": (-2.80, 3.00, 2.00),
                "NE2": (-1.50, 3.40, 0.90),
                "CD": (-2.20, 3.90, 1.60),
            },
            Role.DONOR,
        ),
        make_dipole_group(
            "GLY",
            {"N": (1.70, 3.30, -0.90), "CA": (2.60, 4.20, -0.40), "C": (3.50, 3.80, 0.70)},
        ),
    ]

    ligand = _ts_ligand(
        "TSA",
        {
            "C1": (0.00, 0.00, 0.00),  # carbonyl carbon under attack
            "O1": (0.00, 1.30, 0.00),  # oxyanion, charge develops here
            "O2": (1.25, -0.60, 0.00),  # leaving group oxygen
            "C2": (2.55, -0.05, 0.10),  # alkyl carbon
        },
        rasa={"C2": 0.75},  # leaving group points at solvent
    )

    return build_constraint_set(
        mechanism_id=mechanism.id if mechanism else "covalent-triad",
        theozyme_id="cys-his-asn-gln-dipole",
        groups=groups,
        ligand=ligand,
        product_margin_min=2.5,
        ddg_ceiling=-18.0,
    )


def zinc_hydrolase(
    mechanism: Mechanism | None = None,
    ts_records=None,
    *,
    general_base: bool = True,
) -> AtomConstraintSet:
    """Zn(II) Lewis acid activating a hydroxide, optionally with a general base."""
    zn = (0.0, 0.0, 0.0)
    groups = [
        make_group(
            "HIS",
            {"NE2": (2.05, 0.00, 0.00), "CE1": (2.95, 0.90, 0.30), "ND1": (4.20, 0.45, 0.25)},
            Role.METAL_LIGAND,
        ),
        make_group(
            "HIS",
            {"NE2": (-1.02, 1.78, 0.00), "CE1": (-1.55, 2.80, 0.75), "ND1": (-2.30, 3.75, 0.15)},
            Role.METAL_LIGAND,
        ),
        make_group(
            "ASP",
            {"OD1": (-1.02, -1.78, 0.00), "OD2": (-2.10, -2.45, 0.40), "CG": (-1.30, -2.75, -0.55)},
            Role.METAL_LIGAND,
        ),
    ]

    if general_base:
        # One glutamate, positioned to deprotonate the zinc-bound water.
        groups.append(
            make_group(
                "GLU",
                {
                    "OE1": (0.90, -1.35, 3.40),
                    "OE2": (2.05, -2.20, 2.15),
                    "CD": (1.55, -1.30, 2.55),
                },
                Role.BASE,
                pka_target=6.5,
            )
        )

    ligand = _ts_ligand(
        "TSZ",
        {
            "O1": (0.35, 0.00, 1.95),  # zinc-bound hydroxide, the nucleophile
            "C1": (0.70, -0.30, 3.35),  # carbonyl carbon under attack
            "O2": (0.20, 0.55, 4.25),  # oxyanion
            "O3": (1.60, -1.30, 3.70),  # leaving group oxygen
            "C2": (2.60, -1.85, 2.95),  # leaving group carbon
        },
        rasa={"C2": 0.80, "O1": 0.05},
    )

    return build_constraint_set(
        mechanism_id=mechanism.id if mechanism else "zn-hydroxide",
        theozyme_id="zn-his2-asp" + ("-glu-base" if general_base else ""),
        groups=groups,
        ligand=ligand,
        product_margin_min=2.0,
        ddg_ceiling=-22.0 if general_base else -16.0,
        metal="ZN",
        metal_xyz=zn,
    )


EXAMPLES = {
    "cysteine_hydrolase": ("ester_hydrolysis", cysteine_hydrolase),
    "zinc_hydrolase": ("metallohydrolase", zinc_hydrolase),
    "zinc_hydrolase_no_base": (
        "metallohydrolase",
        lambda m=None, ts=None: zinc_hydrolase(m, ts, general_base=False),
    ),
}
