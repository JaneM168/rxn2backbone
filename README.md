# rxn2backbone

Reaction in, protein backbone out.

The design behind this — what each stage emits, where the chain breaks, and
why the stage-03 hand-off is shaped the way it is — is written up in
[`reaction-to-backbone.html`](reaction-to-backbone.html). GitHub serves HTML
as source, so clone the repo and open that file in a browser:

```bash
git clone https://github.com/JaneM168/rxn2backbone && \
  open rxn2backbone/reaction-to-backbone.html   # xdg-open on Linux
```

A hosted copy is at
[claude.ai/artifact/Avk1JoXh5DJH1tsKMqSw9h](https://claude.ai/artifact/Avk1JoXh5DJH1tsKMqSw9h),
which needs access; the file in this repo is the same content and needs none.

No dependencies. Python 3.11+.

```bash
python3 -m rxn2backbone doctor                       # what's installed
python3 -m rxn2backbone mechanisms                   # known reaction classes
python3 -m rxn2backbone emit zinc_hydrolase          # stage-03 hand-off files
python3 -m rxn2backbone run --example cysteine_hydrolase \
    --reaction "CC(=O)OCC>>CC(=O)O.CCO" --backbones 96 --product-margin 3.0
python3 -m unittest discover -s tests                # 49 tests
```

## What actually runs

| Stage | Status | Needs |
|---|---|---|
| 00 mechanism enumeration | **implemented** | — (RDKit only to guess the class) |
| 01 saddle point | adapter | ORCA / Psi4 / xtb |
| 02 theozyme | adapter + worked examples | QM for new cases |
| 03 atom constraints | **implemented** | — |
| 04 scaffolding | adapter | RFdiffusion2 weights + GPU |
| 04 filters | **implemented** | — |
| 05 evolution | wet lab | — |

Stages 01 and 04 cannot run in-process. Each has an `External*` adapter that
shells out to the real tool and raises `ToolUnavailable` with an install hint,
and a `DryRun*` adapter that emits schema-valid placeholder output so the
orchestration, caching and filters can be exercised without a GPU.

Dry-run transition states are marked `irc_verified=False`, so they fail
`validate()` unless the caller passes `allow_unverified_ts=True`. Placeholder
numbers cannot quietly become results.

## The hand-off object

Stage 03 is the interface the system is shaped around, and its job is to send
as little as possible:

```python
from rxn2backbone import examples, to_scaffolder_input

cs = examples.zinc_hydrolase(general_base=True)
to_scaffolder_input(cs)["motif"]
# {'atoms': [...], 'indexed': False,
#  'rotamers': 'infer', 'sequence_indices': 'infer'}
```

Rotamers and sequence indices are deliberately absent. Supplying them measures
*worse* than letting an atom-level model infer them — worse even than
supplying the native values from a real enzyme. `AtomConstraintSet` keeps the
fields so legacy consumers can be fed, and warns (`DeprecatedFieldWarning`)
when they are set.

## Validation encodes the failure modes

Each check corresponds to a mistake otherwise discovered months later:

- `TSRecord.validate()` rejects any saddle point without exactly one imaginary
  mode, or whose IRC was never run.
- `Group` rejects a base or acid with no `pka_target` — a base without a
  target pKa gives stage 04 nothing to score, which is how the loop stays open.
- `AtomConstraintSet.validate()` rejects a non-positive `product_margin_min`,
  the only place in the whole pipeline where turnover is represented.
- A metal with no `metal_xyz`, or coordinating atoms outside 1.7–2.6 Å, is a
  broken theozyme and is refused rather than passed downstream.

## Filters

The in-silico success criterion follows the published definition: every heavy
atom of the catalytic residues within **1.5 Å**, aligned on the N, CA, C of
those same residues, and no atom within 1.5 Å of the ligand.

Superposition uses Horn's quaternion method, which always yields a proper
rotation. That matters here: a theozyme and its mirror image place the same
atoms at the same distances and catalyse different stereochemistry, so a fit
that silently reflected would score an enantiomeric design as perfect. A test
asserts a chiral motif does *not* superimpose on its mirror image — and
another asserts that a planar one does, because for flat motifs a reflection
really is a rotation.

## What this is not

Stage 00 is a lookup table, not inference. A balanced equation does not name a
mechanism, so the table holds the known alternatives per class and the
pipeline carries all of them forward in parallel — four for ester hydrolysis.
Nothing here decides between them; that is what the plate is for.

The example theozyme coordinates are constructed to respect the distances the
chemistry requires. They are not from any crystal structure.

## Wiring up the real tools

Both `External*` adapters stop at `NotImplementedError` with a description of
what remains. For stage 01 that is a parser extracting geometry, imaginary
modes, IRC endpoints and the reactant-to-TS dipole change. For stage 04 it is
the model entry point plus a reader turning output PDBs into `Design` objects;
`to_scaffolder_input()` already produces the config and `write_motif_pdb()`
the motif file.

## Reference

Ahern et al., *Atom-level enzyme active site scaffolding using RFdiffusion2*,
Nature Methods 2025. [doi:10.1038/s41592-025-02975-x](https://doi.org/10.1038/s41592-025-02975-x)
(PMC12791007, via PubMed). The 1.5 Å criterion, the atom-level hand-off and
the rotamer/index ablation come from there. The turnover constraint, the
pKa loop and the durable/disposable cache split do not — those are the spec's
argument, not the paper's.
