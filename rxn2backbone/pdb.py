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
    atoms: Sequence[PDBAtom], positions: Iterable[CatalyticPosition]
) -> tuple[dict[str, Vec3], dict[str, Vec3]]:
    """Split the named residues into (all heavy atoms, backbone N/CA/C)."""
    wanted = set(positions)
    heavy: dict[str, Vec3] = {}
    backbone: dict[str, Vec3] = {}
    for atom in atoms:
        if atom.position not in wanted or atom.element == "H":
            continue
        label = f"{atom.chain}{atom.resseq}:{atom.name}"
        if atom.name in BACKBONE:
            backbone[label] = atom.xyz
        else:
            # Only sidechain atoms are measured; the backbone is what we fit on.
            heavy[label] = atom.xyz
    return heavy, backbone


def design_from_pdbs(
    *,
    design_id: str,
    mechanism_id: str,
    design_pdb: str,
    prediction_pdb: str,
    catalytic_positions: Sequence[CatalyticPosition],
    ligand_resnames: Sequence[str] = (),
    sequence: str = "",
) -> Design:
    """Build a `Design` from a designed structure and its prediction.

    `catalytic_positions` names where the catalytic residues ended up. We do
    not supply those positions to the model -- it chooses them -- so they come
    back from its output metadata and have to be passed in here.

    The two files must use the same numbering for the catalytic residues,
    which is the normal case when the prediction is folded from the designed
    sequence.
    """
    design_atoms = parse_pdb(design_pdb)
    predicted_atoms = parse_pdb(prediction_pdb)

    cat, cat_bb = _select(design_atoms, catalytic_positions)
    pred, pred_bb = _select(predicted_atoms, catalytic_positions)

    if not cat:
        raise PDBError(
            f"{design_id}: no sidechain atoms at {list(catalytic_positions)} in the "
            "design. Check the chain and residue numbers from the model's output."
        )
    shared = set(cat) & set(pred)
    if not shared:
        raise PDBError(
            f"{design_id}: design and prediction share no catalytic sidechain "
            f"atoms. Design has {sorted(cat)[:4]}..., prediction has "
            f"{sorted(pred)[:4]}... -- are they numbered the same?"
        )
    if len(set(cat_bb) & set(pred_bb)) < 3:
        raise PDBError(
            f"{design_id}: fewer than 3 shared backbone atoms to align on "
            f"({sorted(set(cat_bb) & set(pred_bb))})"
        )

    ligand_set = {r.upper() for r in ligand_resnames}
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
    )


def expected_residues(cs: AtomConstraintSet) -> list[str]:
    """Residue identities the model is expected to place, in motif order.

    Useful for checking that an output actually contains the constellation
    that was asked for, rather than something that merely folded.
    """
    return [g.residue for g in cs.groups if g.role is not Role.DIPOLE]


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
