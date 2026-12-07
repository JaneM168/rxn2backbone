"""Command line: `python -m rxn2backbone`."""

from __future__ import annotations

import argparse
import json
import os
import sys

from .adapters import (
    DryRunBackbone,
    DryRunSaddlePoint,
    ExternalBackbone,
    ExternalSaddlePoint,
    ToolUnavailable,
)
from .constraints import to_scaffolder_input, write_motif_pdb
from .examples import EXAMPLES
from .mechanisms import MECHANISM_TABLE, Reaction, UnknownReactionClass
from .pipeline import run as run_pipeline
from .store import Store
from .types import to_json


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rxn2backbone",
        description="Reaction in, protein backbone out.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="run the pipeline end to end")
    run_cmd.add_argument("--reaction", help="atom-mapped reaction SMILES")
    run_cmd.add_argument(
        "--class",
        dest="reaction_class",
        help=f"reaction class; one of {', '.join(sorted(MECHANISM_TABLE))}",
    )
    run_cmd.add_argument(
        "--example",
        choices=sorted(EXAMPLES),
        help="use a built-in theozyme (and its reaction class)",
    )
    run_cmd.add_argument("--workdir", default="work")
    run_cmd.add_argument("--backbones", type=int, default=24)
    run_cmd.add_argument("--seed", type=int, default=0)
    run_cmd.add_argument(
        "--real",
        action="store_true",
        help="use external tools instead of dry-run adapters (needs QM + GPU)",
    )
    run_cmd.add_argument("--product-margin", type=float, default=None)
    run_cmd.add_argument("--json", action="store_true", help="emit JSON, not a report")

    emit = sub.add_parser("emit", help="write the stage-03 hand-off for one example")
    emit.add_argument("example", choices=sorted(EXAMPLES))
    emit.add_argument("--outdir", default="out")

    sub.add_parser("mechanisms", help="list the known reaction classes")

    doctor = sub.add_parser("doctor", help="report which external tools are present")
    doctor.add_argument("--quiet", action="store_true")
    return parser


def _cmd_mechanisms() -> int:
    for cls in sorted(MECHANISM_TABLE):
        print(f"{cls}")
        for m in MECHANISM_TABLE[cls]:
            kind = "concerted" if m.concerted else f"{len(m.steps)} steps"
            rds = m.steps[m.rate_determining_index].name
            print(f"    {m.id:<16} {kind:<10} rate-determining: {rds}")
    return 0


def _cmd_doctor(quiet: bool) -> int:
    saddle = ExternalSaddlePoint()
    backbone = ExternalBackbone()
    rows = [
        ("quantum chemistry (stage 01)", saddle.program or "MISSING"),
        ("scaffolding model (stage 04)", backbone.program or "MISSING"),
    ]
    try:
        import rdkit  # type: ignore # noqa: F401

        rows.append(("rdkit (reaction classification)", "present"))
    except ImportError:
        rows.append(("rdkit (reaction classification)", "MISSING"))

    missing = sum(1 for _, v in rows if v == "MISSING")
    if not quiet:
        for label, value in rows:
            print(f"{label:<34} {value}")
        if missing:
            print(
                f"\n{missing} of {len(rows)} unavailable. "
                "Stages 00, 03 and the stage-04 filters still run; "
                "01 and 04 fall back to dry-run adapters."
            )
    return 0 if missing == 0 else 1


def _cmd_emit(example: str, outdir: str) -> int:
    _, builder = EXAMPLES[example]
    cs = builder()
    os.makedirs(outdir, exist_ok=True)

    pdb_path = os.path.join(outdir, f"{example}_motif.pdb")
    json_path = os.path.join(outdir, f"{example}_constraints.json")
    config_path = os.path.join(outdir, f"{example}_scaffolder.json")

    write_motif_pdb(cs, pdb_path)
    with open(json_path, "w", encoding="utf-8") as fh:
        fh.write(to_json(cs))
    with open(config_path, "w", encoding="utf-8") as fh:
        json.dump(to_scaffolder_input(cs), fh, indent=2, sort_keys=True)

    print(f"{cs.constraint_atom_count} motif atoms, {len(cs.groups)} groups, "
          f"{cs.residue_islands} residue islands")
    for path in (pdb_path, json_path, config_path):
        print(f"  wrote {path}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    if args.example:
        reaction_class, builder = EXAMPLES[args.example]
    elif args.reaction_class:
        reaction_class, builder = args.reaction_class, None
    else:
        print("error: pass --example, or --reaction with --class", file=sys.stderr)
        return 2

    if builder is None:
        print(
            "error: no theozyme builder for a bare reaction yet. Stage 02 is "
            "an adapter, not an implementation -- use --example, or import "
            "rxn2backbone and pass your own builder to run().",
            file=sys.stderr,
        )
        return 2

    smiles = args.reaction or "CC(=O)OCC>>CC(=O)O.CCO"
    reaction = Reaction(smiles, reaction_class=reaction_class)

    if args.real:
        saddle, backbone = ExternalSaddlePoint(), ExternalBackbone()
        for adapter, stage in ((saddle, "01"), (backbone, "04")):
            if not adapter.available():
                print(
                    f"error: --real given but stage {stage} has no tool on PATH. "
                    "Run `rxn2backbone doctor`.",
                    file=sys.stderr,
                )
                return 1
        allow_unverified = False
    else:
        saddle = DryRunSaddlePoint(seed=args.seed)
        backbone = DryRunBackbone(seed=args.seed, backbones=args.backbones)
        allow_unverified = True

    try:
        result = run_pipeline(
            reaction,
            theozyme_builder=lambda m, ts: builder(m, ts),
            store=Store(os.path.join(args.workdir, "cache")),
            saddle_adapter=saddle,
            backbone_adapter=backbone,
            workdir=args.workdir,
            allow_unverified_ts=allow_unverified,
            product_margin=args.product_margin,
        )
    except (UnknownReactionClass, ToolUnavailable) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(
            json.dumps(
                {
                    "reaction": reaction.smiles,
                    "mechanisms": [
                        {
                            "id": r.mechanism.id,
                            "steps": len(r.mechanism.steps),
                            "ts_records": len(r.ts_records),
                            "cache_hits": r.cache_hits,
                            "designs": len(r.designs),
                            "passed": len(r.passed),
                            "success_rate": r.success_rate,
                            "warnings": r.warnings,
                            "error": r.error,
                        }
                        for r in result.runs
                    ],
                    "total_designs": result.total_designs,
                    "total_passed": result.total_passed,
                },
                indent=2,
            )
        )
    else:
        print(result.report())
        if not args.real:
            print(
                "\nnote: stages 01 and 04 ran as dry-run adapters. "
                "The RMSD arithmetic and the filters are real; the "
                "coordinates they ran on are not."
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "mechanisms":
        return _cmd_mechanisms()
    if args.command == "doctor":
        return _cmd_doctor(args.quiet)
    if args.command == "emit":
        return _cmd_emit(args.example, args.outdir)
    if args.command == "run":
        return _cmd_run(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
