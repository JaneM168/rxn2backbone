# rxn2backbone

Reaction in, protein backbone out.

The design behind this — what each stage emits, where the chain breaks, and
why the stage-03 hand-off is shaped the way it is — is written up at
**[janem168.github.io/rxn2backbone](https://janem168.github.io/rxn2backbone/)**.
Its source is [`reaction-to-backbone.html`](reaction-to-backbone.html) in this
repo, which GitHub serves as source rather than rendering.

No dependencies. Python 3.11+.

```bash
python3 -m rxn2backbone doctor                       # what's installed
python3 -m rxn2backbone mechanisms                   # known reaction classes
python3 -m rxn2backbone emit zinc_hydrolase          # stage-03 hand-off files
python3 -m rxn2backbone bundle zinc_hydrolase        # submit-ready stage-04 job
python3 -m rxn2backbone positions --trb-dir outputs/backbones \
    --constraints inputs/constraints.json            # where the residues landed
python3 -m rxn2backbone run --example cysteine_hydrolase \
    --reaction "CC(=O)OCC>>CC(=O)O.CCO" --backbones 96 --product-margin 3.0
python3 -m unittest discover -s tests                # 133 tests
```

## What actually runs

| Stage | Status | Needs |
|---|---|---|
| 00 mechanism enumeration | **implemented** | — (RDKit only to guess the class) |
| 01 saddle point (run) | adapter | ORCA / Psi4 / xtb |
| 01 output parser | **implemented** | — |
| 02 theozyme | adapter + worked examples | QM for new cases |
| 03 atom constraints | **implemented** | — |
| 04 inputs (job bundle) | **implemented** | — |
| 04 scaffolding | adapter | RFdiffusion2 weights + GPU |
| 04 positions from .trb | **implemented** | — |
| 04 output reader | **implemented** | — |
| 04 filters | **implemented** | — |
| 05 evolution | wet lab | — |

Stages 01 and 04 cannot run in-process. Each has an `External*` adapter that
shells out to the real tool and raises `ToolUnavailable` with an install hint,
and a `DryRun*` adapter that emits schema-valid placeholder output so the
orchestration, caching and filters can be exercised without a GPU.

Dry-run transition states are marked `irc_verified=False`, so they fail
`validate()` unless the caller passes `allow_unverified_ts=True`. Placeholder
numbers cannot quietly become results.

## Stage 04 without a GPU

The sampling itself needs a GPU; everything on either side of it does not.
`bundle` writes a directory that is ready to submit:

```
jobs/zinc_hydrolase/
  inputs/motif.pdb            atomized motif, metal at its theozyme position
  inputs/constraints.json     the full constraint set, round-trippable
  inputs/scaffolder.json      indexed=false, rotamers=infer
  config/job.yaml             sampling depth, success criteria, the 3 commands
  run.sh                      scaffold → sequence → fold → screen
  submit.sbatch               the same under SLURM
  screen.py                   CPU-only; needs nothing but this package
  manifest.json               what was generated, from what, when
  README.md                   what to check before running
```

The three command lines in `config/job.yaml` are the only part of the bundle
not determined by this package — they depend on how the models are installed —
and they are in one place so they can be checked in one place.

Coming back, `rxn2backbone.pdb` turns the output PDBs into `Design` objects.
It parses by column position rather than whitespace, because an atom named
`CA` and a residue named `CA` are different things. `verify_constellation()`
checks the residue at each catalytic position is the one that was asked for:
a mis-mapped position otherwise yields an excellent RMSD against the wrong
sidechains, and nothing downstream would notice.

### Dipole groups are measured, not fitted on

Normally the sidechain is measured and N/CA/C is the frame. A dipole group
inverts that: an oxyanion hole formed by the local helix dipole has no
sidechain, so its backbone *is* the functional element. Fitting on it would
absorb its own error into the superposition — displace the oxyanion hole of
the worked cysteine triad by 4 Å and it reports 0.80 Å and passes. Measured
against the frame set by the sidechain-bearing residues, the same design
reports 2.62 Å and fails.

So `design_from_pdbs(dipole_positions=...)` moves those N/CA/C into the
measured set and out of the fit, and `split_positions()` picks them out of the
position list by motif order. `catalytic_positions` therefore covers every
group, dipole groups included — a position you do not supply is a constraint
you asked the model to satisfy and then never checked.

One thing the bundle cannot generate is `outputs/catalytic_positions.json`,
mapping each design to where its catalytic residues landed. The model chooses
those indices — the whole point of the atom-level hand-off is that we do not
supply them — so they exist only after it has run.

### Exercising it without a GPU

The sampling needs a GPU; steps 4 and 5 do not. `tools/fake_stage04.py` fills
a bundle's `outputs/` with fabricated designs, predictions and `.trb` files so
the whole CPU half can be run and tested:

```bash
python3 -m rxn2backbone bundle zinc_hydrolase
python3 tools/fake_stage04.py jobs/zinc_hydrolase
```

The cases come from the constraint set rather than a fixed list, so a theozyme
with a metal gets a displaced metal and a missing one, and a theozyme with a
dipole group gets a displaced oxyanion hole. Each is there to make one filter
fire:

```
design_0001,True,0.318,1.968,1.97 2.15 2.22 3.10
design_0004,False,0.283,13.779,          no ZN in the prediction
design_0003,False,0.316,0.900,0.90 ...   ZN 3 A out of its sphere
design_0009,False,2.778,1.798,1.80 ...    constellation scattered
```

The residue numbers it hands out are deliberately not 1..N: a bug that assumed
motif numbering carried through to the design would pass against 1..N and fail
against anything a real model chose, and a test pins that.

Every directory it writes gets a `FABRICATED.md`. A `ranked.csv` of invented
numbers read out of context is indistinguishable from a result, which is also
why `jobs/` is gitignored.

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

### The metal is checked coming back, too

`AtomConstraintSet.validate()` enforces a 1.7–2.6 Å coordination window on the
theozyme going out. Nothing enforced it on the way back, and the metal is
neither a catalytic residue nor part of the transition-state ligand, so it was
invisible to every filter: a zinc 3 Å out of its site passed with a 0.51 Å
constellation RMSD.

`design_from_pdbs(metal_resname="ZN")` now reads the metal out of the
prediction, puts it in the clash check, and `screen()` checks the coordination
sphere against the same window — `METAL_COORD_MIN`/`METAL_COORD_MAX` in
`types.py`, one pair of numbers for both directions. Too close is reported as
a clash rather than a bond, a missing metal fails rather than passing by
default, and two metals are refused as ambiguous instead of guessed.

Candidates are matched by atom *name*, not position: two HIS groups contribute
the same names, so no atom can be attributed to one group over the other. The
sphere as a whole is what gets checked.

### A covalent bond is not a clash

A mechanism that goes through a covalent intermediate — an acyl-enzyme, a
Schiff base — is bonded to the ligand at its transition state. That bond is
shorter than the 1.5 Å clash cutoff, so without an exemption every covalent
design fails for doing exactly what it was designed to do: a formed
acyl-enzyme C–O at 1.36 Å reads as the worst clash in the structure.

`Group.covalent_to` names the ligand atom, `AtomConstraintSet.covalent_pairs`
exposes the bonded `(protein atom, ligand atom)` names, and the clash check
skips that one pair. Only that pair — a design that buries the rest of the
ligand still fails, and a test asserts it.

The bond's own length is checked separately, against
`COVALENT_BOND_MIN`/`COVALENT_BOND_MAX` (1.2–2.6 Å). That window is wider
than a completed bond on purpose: stage 01 hands over a saddle point, and at
the saddle point the bond is half made. The worked cysteine triad has its Cys
SG 2.03 Å from the carbonyl carbon, so a window sized for a finished 1.8 Å C–S
bond would reject the very geometry the pipeline exists to design against.
Matching is by atom name, never by residue index — the index is the model's to
choose.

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

## Reading what the real tools produce

Both halves of this were guesswork until they were checked against the actual
formats, so both are now written against real sources rather than assumption.

**Stage 01 — `orca.py`.** Validated against real ORCA 6.0 output (cclib's
regression corpus: a frequency job and a geometry optimization). ORCA has
moved the frequency block between major versions — bare, then with a scaling
factor, then with a point group and an `Irrep` column — and all four layouts
parse to the same numbers. An imaginary mode is detected from the sign of the
frequency, not from the `***imaginary mode***` annotation, because the sign is
in the number and the annotation text has changed.

`ts_record_from_orca()` takes the transition state *and* the reactant, because
the two quantities stage 02 needs are both differences: the barrier is TS minus
reactant, and `delta_mu` is the change in dipole moment on the way up, which is
what the theozyme's dipole groups are built to stabilise.

The IRC is the one part not validated against a real file — ORCA's IRC output
was not in the corpus — so `irc_verified` is set only by a marker found in a
file passed explicitly as the IRC job, and the markers sit in `IRC_MARKERS`
where they can be corrected in one place.

**Stage 04 — `trb.py`.** The positions file is no longer written by hand.
RFdiffusion2 saves a `.trb` beside every design, and
`rf_diffusion/contigs.py::get_mappings()` puts `con_ref_pdb_idx` (input motif
numbering) and `con_hal_pdb_idx` (output numbering) in it as parallel lists.
Since `write_motif_pdb()` writes group *i* as chain A residue *i+1*, a
reference residue number *is* a motif group index, which makes the mapping
exact rather than inferred.

One detail from `run_inference.py` that matters: with
`inference.contig_as_guidepost` — the mode an atomized motif uses —
`con_hal_pdb_idx` is overwritten with the *inferred* guidepost locations and
the original kept as `con_hal_pdb_idx_literal`. The inferred one is where the
residues actually ended up, so that is the one used.

A `.trb` is a Python pickle, so reading one executes what it contains. That is
RFdiffusion2's choice of format; read only your own runs.

## Wiring up the real tools

`ExternalSaddlePoint.parse()` reads ORCA output and needs no ORCA on PATH, so
output produced anywhere — a cluster, a collaborator, an archive — can be read
here. `run()` shells out and then parses.

`ExternalBackbone.prepare()` writes the job bundle described above and needs
no GPU, so `run()` always produces usable inputs before it refuses — the
`ToolUnavailable` it raises names the directory it just wrote. What is not
implemented is submitting from inside this process, which is deliberate: the
sampling belongs on the GPU machine, and the reader for its output
(`rxn2backbone.pdb`) is already here.

## Reference

Ahern et al., *Atom-level enzyme active site scaffolding using RFdiffusion2*,
Nature Methods 2025. [doi:10.1038/s41592-025-02975-x](https://doi.org/10.1038/s41592-025-02975-x)
(PMC12791007, via PubMed). The 1.5 Å criterion, the atom-level hand-off and
the rotamer/index ablation come from there. The turnover constraint, the
pKa loop and the durable/disposable cache split do not — those are the spec's
argument, not the paper's.
