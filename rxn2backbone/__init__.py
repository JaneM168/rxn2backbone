"""rxn2backbone -- reaction in, protein backbone out.

Six stages. Stages 00, 03 and the stage-04 filters are implemented here and
run with no dependencies. Stages 01 and 04 need a quantum chemistry package
and a GPU with model weights, so they are reached through adapters that either
shell out to the real tool or produce marked placeholder output.

    from rxn2backbone import Reaction, run, examples

    result = run(
        Reaction("CC(=O)OCC>>CC(=O)O.CCO", reaction_class="ester_hydrolysis"),
        theozyme_builder=examples.cysteine_hydrolase,
        allow_unverified_ts=True,   # required while stage 01 is a dry run
    )
    print(result.report())
"""

from .adapters import (
    DryRunBackbone,
    DryRunSaddlePoint,
    ExternalBackbone,
    ExternalSaddlePoint,
    ToolUnavailable,
)
from .bundle import JobSpec, write_bundle
from .constraints import (
    build_constraint_set,
    make_dipole_group,
    make_group,
    minimal_atom_names,
    to_scaffolder_input,
    write_motif_pdb,
)
from .filters import (
    CATALYTIC_RMSD_CUTOFF,
    LIGAND_CLASH_CUTOFF,
    catalytic_rmsd,
    coordination_distances,
    screen,
    screen_all,
    success_rate,
)
from .mechanisms import MECHANISM_TABLE, Reaction, enumerate_mechanisms
from .pdb import (
    PDBAtom,
    PDBError,
    design_from_pdbs,
    dipole_flags,
    expected_residues,
    parse_pdb,
    read_pdb,
    split_positions,
    verify_constellation,
)
from .orca import OrcaParseError, OrcaResult, parse_orca, read_orca, ts_record_from_orca
from .pipeline import PipelineResult, run
from .store import Store
from .trb import TrbError, positions_from_trb, read_trb, write_positions_file
from .types import (
    METAL_COORD_MAX,
    METAL_COORD_MIN,
    AtomConstraintSet,
    ConstraintAtom,
    DeprecatedFieldWarning,
    Design,
    Group,
    Ligand,
    Mechanism,
    Metal,
    Role,
    Step,
    TSRecord,
    to_json,
)

__version__ = "0.1.0"

__all__ = [
    "AtomConstraintSet",
    "CATALYTIC_RMSD_CUTOFF",
    "ConstraintAtom",
    "DeprecatedFieldWarning",
    "Design",
    "DryRunBackbone",
    "DryRunSaddlePoint",
    "ExternalBackbone",
    "ExternalSaddlePoint",
    "Group",
    "JobSpec",
    "LIGAND_CLASH_CUTOFF",
    "Ligand",
    "MECHANISM_TABLE",
    "METAL_COORD_MAX",
    "METAL_COORD_MIN",
    "Mechanism",
    "Metal",
    "OrcaParseError",
    "OrcaResult",
    "PDBAtom",
    "PDBError",
    "PipelineResult",
    "Reaction",
    "Role",
    "Step",
    "Store",
    "TSRecord",
    "TrbError",
    "ToolUnavailable",
    "build_constraint_set",
    "catalytic_rmsd",
    "coordination_distances",
    "design_from_pdbs",
    "dipole_flags",
    "enumerate_mechanisms",
    "expected_residues",
    "make_dipole_group",
    "make_group",
    "minimal_atom_names",
    "parse_orca",
    "parse_pdb",
    "positions_from_trb",
    "read_orca",
    "read_pdb",
    "read_trb",
    "run",
    "screen",
    "screen_all",
    "split_positions",
    "success_rate",
    "to_json",
    "ts_record_from_orca",
    "to_scaffolder_input",
    "verify_constellation",
    "write_bundle",
    "write_positions_file",
    "write_motif_pdb",
]
