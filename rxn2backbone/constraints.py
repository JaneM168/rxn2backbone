"""Stage 03: theozyme -> atom constraint set.

The stage with no standard tool, and the one the whole pipeline is shaped
around. Its job is to send the generative model as little as possible:
functional-group atom positions, residue identity, and nothing the model can
work out for itself.

Minimal atom sets below follow published theozymes. The lysine entry is the
retroaldolase case -- CE and NZ only, enough to orient the nitrogen for
nucleophilic attack and nothing more.
"""

from __future__ import annotations

from .types import (
    AtomConstraintSet,
    ConstraintAtom,
    Group,
    Ligand,
    Metal,
    Role,
    TSRecord,
    Vec3,
)

# Every heavy atom of the sidechain, tip first. Useful when you want to hand
# over more than the minimum, which you usually should not.
SIDECHAIN_ATOMS: dict[str, tuple[str, ...]] = {
    "ASP": ("OD1", "OD2", "CG", "CB"),
    "GLU": ("OE1", "OE2", "CD", "CG", "CB"),
    "HIS": ("ND1", "CE1", "NE2", "CD2", "CG", "CB"),
    "SER": ("OG", "CB"),
    "THR": ("OG1", "CG2", "CB"),
    "CYS": ("SG", "CB"),
    "LYS": ("NZ", "CE", "CD", "CG", "CB"),
    "ARG": ("NH1", "NH2", "NE", "CZ", "CD", "CG", "CB"),
    "ASN": ("OD1", "ND2", "CG", "CB"),
    "GLN": ("OE1", "NE2", "CD", "CG", "CB"),
    "TYR": ("OH", "CZ", "CE1", "CE2", "CD1", "CD2", "CG", "CB"),
    "TRP": ("NE1", "CD1", "CE2", "CZ2", "CH2", "CZ3", "CE3", "CD2", "CG", "CB"),
    "MET": ("SD", "CE", "CG", "CB"),
}

# The smallest set that still fixes the chemistry, per role.
MINIMAL_ATOMS: dict[tuple[str, Role], tuple[str, ...]] = {
    ("ASP", Role.BASE): ("OD1", "OD2", "CG"),
    ("ASP", Role.METAL_LIGAND): ("OD1", "OD2"),
    ("GLU", Role.BASE): ("OE1", "OE2", "CD"),
    ("GLU", Role.METAL_LIGAND): ("OE1", "OE2"),
    ("HIS", Role.BASE): ("ND1", "CE1", "NE2"),
    ("HIS", Role.ACID): ("ND1", "CE1", "NE2"),
    ("HIS", Role.METAL_LIGAND): ("NE2", "CE1", "ND1"),
    ("SER", Role.NUCLEOPHILE): ("OG", "CB"),
    ("CYS", Role.NUCLEOPHILE): ("SG", "CB"),
    ("LYS", Role.NUCLEOPHILE): ("NZ", "CE"),
    ("TYR", Role.DONOR): ("OH", "CZ"),
    ("ASN", Role.DONOR): ("OD1", "ND2", "CG"),
    ("GLN", Role.DONOR): ("OE1", "NE2", "CD"),
    ("THR", Role.DONOR): ("OG1", "CB"),
    ("ARG", Role.DONOR): ("NH1", "NH2", "NE", "CZ"),
    ("SER", Role.DONOR): ("OG", "CB"),
}

# Reference pKa in water. The point of carrying a target is that the protein
# will not deliver these values; stage 04 has to be scored on what it does.
REFERENCE_PKA: dict[str, float] = {
    "ASP": 3.9,
    "GLU": 4.3,
    "HIS": 6.0,
    "CYS": 8.3,
    "TYR": 10.1,
    "LYS": 10.5,
    "ARG": 12.5,
    "SER": 13.0,
}

BACKBONE_ATOMS = ("N", "CA", "C")


class TheozymeError(ValueError):
    """The theozyme cannot be expressed as an atom constraint set."""


def minimal_atom_names(residue: str, role: Role) -> tuple[str, ...]:
    """Smallest atom set that fixes this residue's contribution."""
    residue = residue.upper()
    key = (residue, role)
    if key in MINIMAL_ATOMS:
        return MINIMAL_ATOMS[key]
    if residue in SIDECHAIN_ATOMS:
        # Fall back to the tip three atoms, which fixes position and orientation.
        return SIDECHAIN_ATOMS[residue][:3]
    raise TheozymeError(
        f"no atom set known for {residue!r} in role {role.value!r}; "
        f"known residues: {', '.join(sorted(SIDECHAIN_ATOMS))}"
    )


def make_group(
    residue: str,
    coords: dict[str, Vec3],
    role: Role | str,
    *,
    pka_target: float | None = None,
    tolerance: float = 1.0,
    minimal: bool = True,
    covalent_to: str | None = None,
) -> Group:
    """Build one catalytic group from a coordinate dict.

    With `minimal=True` only the atoms that fix the chemistry are kept. Extra
    atoms are not free: each one is a constraint the model must satisfy, and
    constraints it did not need cost solutions.
    """
    residue = residue.upper()
    role = Role(role) if isinstance(role, str) else role

    wanted = minimal_atom_names(residue, role) if minimal else tuple(coords)
    missing = [n for n in wanted if n not in coords]
    if missing:
        raise TheozymeError(
            f"{residue}: missing coordinates for {', '.join(missing)}. "
            f"Supplied: {', '.join(sorted(coords)) or '(none)'}"
        )

    if pka_target is None and role in (Role.BASE, Role.ACID):
        pka_target = REFERENCE_PKA.get(residue)
        if pka_target is None:
            raise TheozymeError(
                f"{residue} has role {role.value} and no reference pKa; pass pka_target"
            )

    atoms = [ConstraintAtom(name, tuple(coords[name]), tolerance) for name in wanted]
    return Group(
        residue=residue,
        atoms=atoms,
        role=role,
        pka_target=pka_target,
        covalent_to=covalent_to,
    )


def make_dipole_group(
    residue: str, coords: dict[str, Vec3], *, tolerance: float = 1.0
) -> Group:
    """Backbone atoms held as a functional element, not as a frame.

    This is how an oxyanion hole gets its helix dipole: 3-4 backbone atoms
    beside the nucleophile, forcing the local backbone into the right region
    of Ramachandran space. They are part of the motif for what they do, not
    for where a sidechain hangs off them.
    """
    wanted = [n for n in BACKBONE_ATOMS if n in coords]
    if len(wanted) < 2:
        raise TheozymeError(
            f"{residue}: a dipole group needs at least 2 of N, CA, C; got {sorted(coords)}"
        )
    atoms = [ConstraintAtom(n, tuple(coords[n]), tolerance) for n in wanted]
    return Group(residue=residue.upper(), atoms=atoms, role=Role.DIPOLE)


def ligand_from_ts(
    ts: TSRecord,
    *,
    name: str = "TS",
    partial: bool = True,
    rasa: dict[str, float] | None = None,
    include: set[str] | None = None,
    tolerance: float = 0.5,
) -> Ligand:
    """Turn a TS record's geometry into ligand context.

    `partial=True` is the normal case and the reason stage 01 is allowed to
    truncate: hand over the atoms the saddle-point search actually resolved
    and let the model infer the rest of the conformer.
    """
    atoms = []
    for i, (element, xyz) in enumerate(ts.geometry):
        atom_name = f"{element}{i + 1}"
        if include is not None and atom_name not in include:
            continue
        atoms.append(ConstraintAtom(atom_name, tuple(xyz), tolerance))
    if not atoms:
        raise TheozymeError("ligand would have no atoms after filtering")
    return Ligand(name=name, atoms=atoms, partial=partial, rasa=rasa or {})


def centre_of_mass(groups: list[Group], ligand: Ligand) -> Vec3:
    pts = [a.xyz for g in groups for a in g.atoms] + [a.xyz for a in ligand.atoms]
    n = float(len(pts))
    return (
        sum(p[0] for p in pts) / n,
        sum(p[1] for p in pts) / n,
        sum(p[2] for p in pts) / n,
    )


def build_constraint_set(
    *,
    mechanism_id: str,
    theozyme_id: str,
    groups: list[Group],
    ligand: Ligand,
    product_margin_min: float = 2.0,
    ddg_ceiling: float | None = None,
    metal: Metal | str | None = None,
    metal_xyz: Vec3 | None = None,
    ori: Vec3 | None = None,
) -> AtomConstraintSet:
    """Assemble and validate the hand-off object.

    `ori` defaults to the centre of mass of the motif, which is the published
    default. Move it to push the active site off-centre -- placing it away
    from a charged end of the substrate leaves that end facing solvent.
    """
    cs = AtomConstraintSet(
        mechanism_id=mechanism_id,
        theozyme_id=theozyme_id,
        groups=groups,
        ligand=ligand,
        product_margin_min=product_margin_min,
        ddg_ceiling=ddg_ceiling,
        metal=Metal(metal) if isinstance(metal, str) else metal,
        metal_xyz=tuple(metal_xyz) if metal_xyz is not None else None,
        ori=ori if ori is not None else centre_of_mass(groups, ligand),
    )
    cs.validate()
    return cs


def write_motif_pdb(cs: AtomConstraintSet, path: str) -> str:
    """Write the constraint atoms as a PDB the scaffolding model can read.

    Catalytic groups go in chain A with one residue per group; the ligand goes
    in chain B as HETATM. Residue numbering here is positional bookkeeping for
    the file format only -- it is not a sequence index and carries no claim
    about where these residues sit in the designed protein.
    """
    lines: list[str] = []
    serial = 1
    for i, group in enumerate(cs.groups, start=1):
        for atom in group.atoms:
            lines.append(_pdb_line("ATOM", serial, atom.name, group.residue, "A", i, atom.xyz))
            serial += 1
    for atom in cs.ligand.atoms:
        lines.append(_pdb_line("HETATM", serial, atom.name, cs.ligand.name[:3].upper(), "B", 1, atom.xyz))
        serial += 1
    if cs.metal is not None:
        if cs.metal_xyz is None:
            raise TheozymeError(
                f"{cs.metal.value} has no metal_xyz; its position is part of the "
                "theozyme and must not be invented at write time."
            )
        lines.append(
            _pdb_line(
                "HETATM",
                serial,
                cs.metal.value,
                cs.metal.value,
                "B",
                2,
                cs.metal_xyz,
                element=cs.metal.value,
            )
        )
        serial += 1
    lines.append("END")
    text = "\n".join(lines) + "\n"
    with open(path, "w", encoding="ascii") as fh:
        fh.write(text)
    return text


def _pdb_line(
    record: str,
    serial: int,
    atom: str,
    resname: str,
    chain: str,
    resseq: int,
    xyz: Vec3,
    *,
    element: str | None = None,
) -> str:
    # PDB columns 77-78 hold the element symbol, right-justified. Taking the
    # first character of the atom name is right for C/N/O/S sidechain atoms and
    # wrong for two-letter elements, which is why metals pass it explicitly.
    element = element or atom[0]
    name = f" {atom:<3}" if len(atom) < 4 else atom
    return (
        f"{record:<6}{serial:>5} {name:<4}{'':1}{resname:>3} {chain}{resseq:>4}{'':4}"
        f"{xyz[0]:>8.3f}{xyz[1]:>8.3f}{xyz[2]:>8.3f}"
        f"{1.0:>6.2f}{0.0:>6.2f}{'':10}{element:>2}"
    )


def to_scaffolder_input(cs: AtomConstraintSet) -> dict:
    """Config for an atom-level scaffolding model.

    Deliberately omits rotamers and sequence indices. They are left for the
    model to infer because inference measures better than supplying them --
    better even than supplying the native values from a real enzyme.
    """
    return {
        "motif": {
            "atoms": [
                {
                    "residue": g.residue,
                    "atom": a.name,
                    "xyz": list(a.xyz),
                    "tolerance": a.tolerance,
                    "role": g.role.value,
                }
                for g in cs.groups
                for a in g.atoms
            ],
            "indexed": False,
            "rotamers": "infer",
            "sequence_indices": "infer",
            # The model has to know these atoms are bonded, not merely close.
            "covalent_links": [
                {"residue": g.residue, "atom": g.atoms[0].name, "ligand_atom": g.covalent_to}
                for g in cs.groups
                if g.covalent_to is not None
            ],
        },
        "ligand": {
            "name": cs.ligand.name,
            "atoms": [{"atom": a.name, "xyz": list(a.xyz)} for a in cs.ligand.atoms],
            "partial": cs.ligand.partial,
            "rasa": cs.ligand.rasa,
        },
        "ori": list(cs.ori) if cs.ori else None,
        "metal": (
            {"element": cs.metal.value, "xyz": list(cs.metal_xyz)} if cs.metal else None
        ),
        "difficulty": {
            "residue_islands": cs.residue_islands,
            "constraint_atoms": cs.constraint_atom_count,
        },
        "scoring": {
            "product_margin_min": cs.product_margin_min,
            "pka_targets": {
                g.residue: g.pka_target for g in cs.groups if g.pka_target is not None
            },
        },
    }
