"""Adapters for the stages that need software this process does not have.

Stage 01 needs a quantum chemistry package. Stage 04 needs model weights and a
GPU. Neither can run inside a pure-Python process, so each is reached through
an adapter with two implementations:

  * `External*` shells out to the real tool and raises `ToolUnavailable` with
    an install hint when it is absent;
  * `DryRun*` produces schema-valid output so the orchestration, the caching
    and the filters can be exercised end to end without either.

Dry-run output is marked `method="dry-run"` and `irc_verified=False`, so a
TSRecord from it fails `validate()` unless the caller opts in. Placeholder
numbers should not be able to masquerade as results.
"""

from __future__ import annotations

import math
import os
import random
import shutil
import subprocess
from dataclasses import dataclass

from .types import AtomConstraintSet, Design, Mechanism, TSRecord, Vec3


class ToolUnavailable(RuntimeError):
    """The external program this stage needs is not on PATH."""


QM_PROGRAMS = ("orca", "psi4", "xtb")
SCAFFOLD_PROGRAMS = ("rfdiffusion2", "rfdiffusion")


def find_program(candidates: tuple[str, ...]) -> str | None:
    for name in candidates:
        path = shutil.which(name)
        if path:
            return path
    return None


# --------------------------------------------------------------------------
# Stage 01: saddle point
# --------------------------------------------------------------------------


@dataclass
class ExternalSaddlePoint:
    """Run a real saddle-point search.

    The sequence is growing-string or NEB for a guess, eigenvector-following
    to the saddle, a frequency calculation, then an IRC. The IRC is not
    optional: without it the result may be a clean saddle point for a
    different reaction.
    """

    program: str | None = None
    method: str = "wB97X-D/def2-TZVP"
    timeout: int = 86_400
    # The reactant and IRC jobs, which the barrier and irc_verified need.
    reactant_output: str | None = None
    irc_output: str | None = None

    def __post_init__(self) -> None:
        self.program = self.program or find_program(QM_PROGRAMS)

    def available(self) -> bool:
        return self.program is not None

    def run(self, mechanism: Mechanism, step_index: int, input_path: str) -> TSRecord:
        if not self.available():
            raise ToolUnavailable(
                "no quantum chemistry program found on PATH (looked for "
                f"{', '.join(QM_PROGRAMS)}). Install one, or use "
                "DryRunSaddlePoint to exercise the pipeline without it."
            )
        cmd = [self.program, input_path]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.timeout)
        if proc.returncode != 0:
            raise RuntimeError(
                f"{self.program} failed with code {proc.returncode}:\n{proc.stderr[-2000:]}"
            )
        return self.parse(mechanism, step_index, self._output_for(input_path))

    @staticmethod
    def _output_for(input_path: str) -> str:
        base, _ = os.path.splitext(input_path)
        return base + ".out"

    def parse(self, mechanism: Mechanism, step_index: int, ts_output: str) -> TSRecord:
        """Turn ORCA output into a TSRecord. Needs no ORCA on PATH.

        Separate from run() so an output file produced anywhere -- a cluster,
        a collaborator, an archive -- can be read here.
        """
        from .orca import OrcaParseError, ts_record_from_orca

        if self.reactant_output is None:
            raise OrcaParseError(
                "reactant_output is not set. The barrier is TS minus reactant "
                "and delta_mu is the change in dipole moment on the way to the "
                "transition state; both need the reactant's output file."
            )
        return ts_record_from_orca(
            mechanism_id=mechanism.id,
            step_index=step_index,
            rate_determining=(step_index == mechanism.rate_determining_index),
            ts_path=ts_output,
            reactant_path=self.reactant_output,
            irc_path=self.irc_output,
            bond_orders={
                f"{a}-{b}": 0.5
                for pair in (mechanism.steps[step_index].breaking,
                             mechanism.steps[step_index].forming)
                for a, b in pair
            },
            method=self.method,
        )


@dataclass
class DryRunSaddlePoint:
    """Schema-valid placeholder output. Never passes validate() by accident."""

    seed: int = 0
    method: str = "dry-run"

    def available(self) -> bool:
        return True

    def run(self, mechanism: Mechanism, step_index: int, input_path: str | None = None) -> TSRecord:
        rng = random.Random(f"{self.seed}:{mechanism.id}:{step_index}")
        step = mechanism.steps[step_index]
        geometry: list[tuple[str, Vec3]] = []
        for i, element in enumerate(("C", "O", "O", "N", "C", "H")):
            angle = 2.0 * math.pi * i / 6.0
            geometry.append(
                (element, (1.4 * math.cos(angle), 1.4 * math.sin(angle), 0.1 * rng.random()))
            )
        bond_orders = {f"{a}-{b}": round(rng.uniform(0.3, 0.7), 2) for a, b in step.breaking}
        bond_orders.update({f"{a}-{b}": round(rng.uniform(0.3, 0.7), 2) for a, b in step.forming})
        return TSRecord(
            mechanism_id=mechanism.id,
            step_index=step_index,
            rate_determining=(step_index == mechanism.rate_determining_index),
            geometry=geometry,
            imaginary_modes=1,
            irc_verified=False,  # deliberately: this is not a verified saddle point
            delta_mu=(round(rng.uniform(-6, 6), 2), round(rng.uniform(-6, 6), 2), 0.0),
            geom_uncertainty=0.05,
            barrier=round(rng.uniform(12, 30), 1),
            barrier_error=2.0,
            bond_orders=bond_orders,
            method=self.method,
        )


# --------------------------------------------------------------------------
# Stage 04: backbone
# --------------------------------------------------------------------------


@dataclass
class ExternalBackbone:
    """Run atom-level scaffolding, sequence design and structure prediction.

    Reference settings from the published pipeline: 100 backbones per case,
    eight sequences each, five structure predictions per sequence.
    """

    program: str | None = None
    backbones: int = 100
    sequences_per_backbone: int = 8
    predictions_per_sequence: int = 5
    timeout: int = 86_400

    def __post_init__(self) -> None:
        self.program = self.program or find_program(SCAFFOLD_PROGRAMS)

    def available(self) -> bool:
        return self.program is not None

    def prepare(self, cs: AtomConstraintSet, workdir: str) -> str:
        """Write a submit-ready job directory. Needs no GPU.

        This is the useful half of the stage and it runs anywhere: motif,
        config, run script, SLURM wrapper and a CPU-only screening script,
        all generated from the constraint set.
        """
        from .bundle import JobSpec, write_bundle

        spec = JobSpec(
            backbones=self.backbones,
            sequences_per_backbone=self.sequences_per_backbone,
            predictions_per_sequence=self.predictions_per_sequence,
        )
        outdir = os.path.join(workdir, "jobs", f"{cs.mechanism_id}_{cs.theozyme_id}")
        write_bundle(cs, outdir, spec)
        return outdir

    def run(self, cs: AtomConstraintSet, workdir: str) -> list[Design]:
        outdir = self.prepare(cs, workdir)
        if not self.available():
            raise ToolUnavailable(
                "no scaffolding model found on PATH (looked for "
                f"{', '.join(SCAFFOLD_PROGRAMS)}). This stage needs model "
                "weights and a GPU; see "
                "https://github.com/RosettaCommons/RFdiffusion2.\n"
                f"A submit-ready job directory was written to {outdir} -- "
                "copy it to a GPU machine and run `bash run.sh` there, then "
                "screen the output with its screen.py (CPU only)."
            )
        raise NotImplementedError(
            f"Inputs are ready at {outdir}. Submitting from inside this "
            "process is not implemented: run `bash run.sh` there, then read "
            "the output back with rxn2backbone.pdb.design_from_pdbs."
        )


@dataclass
class DryRunBackbone:
    """Generate designs by perturbing the constraint set.

    Displacements are drawn so that a realistic fraction land inside the 1.5 A
    success cutoff. This exists to prove the orchestration and the filters
    work, not to predict anything.
    """

    seed: int = 0
    backbones: int = 24
    spread: float = 1.1

    def available(self) -> bool:
        return True

    def run(self, cs: AtomConstraintSet, workdir: str | None = None) -> list[Design]:
        rng = random.Random(f"{self.seed}:{cs.mechanism_id}:{cs.theozyme_id}")
        designs: list[Design] = []

        catalytic: dict[str, Vec3] = {}
        backbone: dict[str, Vec3] = {}
        for i, group in enumerate(cs.groups, start=1):
            for atom in group.atoms:
                catalytic[f"{group.residue}{i}:{atom.name}"] = atom.xyz
            anchor = group.atoms[-1].xyz
            for offset, name in enumerate(("N", "CA", "C")):
                backbone[f"{group.residue}{i}:{name}"] = (
                    anchor[0] + 1.3 * (offset - 1),
                    anchor[1] + 0.6 * offset,
                    anchor[2] - 1.1,
                )

        ligand = {a.name: a.xyz for a in cs.ligand.atoms}
        if cs.metal is not None and cs.metal_xyz is not None:
            ligand[cs.metal.value] = cs.metal_xyz

        for n in range(self.backbones):
            scale = self.spread * rng.random()
            predicted = {
                k: (
                    v[0] + rng.gauss(0, scale),
                    v[1] + rng.gauss(0, scale),
                    v[2] + rng.gauss(0, scale),
                )
                for k, v in catalytic.items()
            }
            predicted_bb = {
                k: (
                    v[0] + rng.gauss(0, scale * 0.4),
                    v[1] + rng.gauss(0, scale * 0.4),
                    v[2] + rng.gauss(0, scale * 0.4),
                )
                for k, v in backbone.items()
            }
            designs.append(
                Design(
                    design_id=f"{cs.mechanism_id}_{cs.theozyme_id}_{n:03d}",
                    mechanism_id=cs.mechanism_id,
                    sequence="",
                    catalytic_atoms=catalytic,
                    catalytic_backbone=backbone,
                    predicted_atoms=predicted,
                    predicted_backbone=predicted_bb,
                    ligand_atoms=ligand,
                    protein_atoms=predicted_bb,
                    # Perturbed like everything else, so the coordination
                    # check is actually exercised by a dry run.
                    predicted_metal=(
                        (
                            cs.metal_xyz[0] + rng.gauss(0, scale * 0.3),
                            cs.metal_xyz[1] + rng.gauss(0, scale * 0.3),
                            cs.metal_xyz[2] + rng.gauss(0, scale * 0.3),
                        )
                        if cs.metal_xyz is not None
                        else None
                    ),
                )
            )
        return designs
