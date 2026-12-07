"""Orchestration: reaction in, ranked designs out.

Shape of the thing: a cache in front of a sampler. Stages 00-02 are keyed and
kept because they are chemistry; stages 03-04 are regenerated on every run
because they are bound to whichever model is current.

Every enumerated mechanism is carried through. Choosing one early is the
failure that invalidates everything downstream, and it cannot be made safely
without the answer the pipeline exists to find.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable

from .adapters import DryRunBackbone, DryRunSaddlePoint
from .filters import FilterResult, screen_all, success_rate
from .mechanisms import Reaction, enumerate_mechanisms, stepwise_warnings
from .store import Store, load_ts_record, ts_record_key
from .types import AtomConstraintSet, Design, Mechanism, TSRecord

TheozymeBuilder = Callable[[Mechanism, list[TSRecord]], AtomConstraintSet]


@dataclass
class MechanismRun:
    mechanism: Mechanism
    ts_records: list[TSRecord]
    cache_hits: int
    constraint_set: AtomConstraintSet | None = None
    designs: list[Design] = field(default_factory=list)
    results: list[FilterResult] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def passed(self) -> list[FilterResult]:
        return [r for r in self.results if r.passed]

    @property
    def success_rate(self) -> float:
        return success_rate(self.results)


@dataclass
class PipelineResult:
    reaction: Reaction
    runs: list[MechanismRun]
    store_stats: dict[str, int]

    @property
    def total_designs(self) -> int:
        return sum(len(r.designs) for r in self.runs)

    @property
    def total_passed(self) -> int:
        return sum(len(r.passed) for r in self.runs)

    def best(self, n: int = 10) -> list[FilterResult]:
        everything = [r for run in self.runs for r in run.results if r.passed]
        everything.sort(key=lambda r: r.catalytic_rmsd or 1e9)
        return everything[:n]

    def report(self) -> str:
        lines = [
            f"reaction   {self.reaction.smiles}",
            f"mechanisms {len(self.runs)} carried in parallel",
            "",
        ]
        for run in self.runs:
            if run.error:
                lines.append(f"  {run.mechanism.id:<16} ERROR  {run.error}")
                continue
            cs = run.constraint_set
            lines.append(
                f"  {run.mechanism.id:<16} "
                f"{len(run.ts_records)} TS ({run.cache_hits} cached)  "
                f"{cs.constraint_atom_count if cs else 0} motif atoms  "
                f"{len(run.passed)}/{len(run.results)} pass  "
                f"({run.success_rate:.0%})"
            )
            for warning in run.warnings:
                lines.append(f"      ! {warning}")
        lines += [
            "",
            f"total      {self.total_passed}/{self.total_designs} designs pass "
            f"the 1.5 A criterion",
        ]
        if self.total_designs:
            lines.append(
                f"           a plate holds 96; this run would fill "
                f"{self.total_passed / 96:.1f}"
            )
        lines.append(f"cache      {self.store_stats or '(empty)'}")
        return "\n".join(lines)


def run(
    reaction: Reaction,
    theozyme_builder: TheozymeBuilder,
    *,
    store: Store | None = None,
    saddle_adapter=None,
    backbone_adapter=None,
    workdir: str = "work",
    allow_unverified_ts: bool = False,
    product_margin: float | None = None,
) -> PipelineResult:
    """Run every candidate mechanism from reaction to screened designs."""
    store = store or Store(os.path.join(workdir, "cache"))
    saddle_adapter = saddle_adapter or DryRunSaddlePoint()
    backbone_adapter = backbone_adapter or DryRunBackbone()
    os.makedirs(workdir, exist_ok=True)

    runs: list[MechanismRun] = []

    for mechanism in enumerate_mechanisms(reaction):
        ts_records: list[TSRecord] = []
        cache_hits = 0
        warnings = list(stepwise_warnings(mechanism))
        error = None

        try:
            # Stage 01 -- durable. One record per elementary step.
            for step_index in range(len(mechanism.steps)):
                key = ts_record_key(
                    mechanism.id,
                    step_index,
                    getattr(saddle_adapter, "method", "unknown"),
                    reaction.smiles,
                )
                payload, was_cached = store.cached(
                    "ts_records",
                    key,
                    lambda m=mechanism, s=step_index: saddle_adapter.run(m, s, None),
                )
                record = load_ts_record(payload)
                cache_hits += int(was_cached)
                if allow_unverified_ts:
                    if not record.irc_verified:
                        warnings.append(
                            f"step {step_index}: IRC not verified "
                            f"(method={record.method}); this is not a result."
                        )
                else:
                    record.validate()
                ts_records.append(record)

            # Stages 02-03 -- disposable. Rebuilt every run.
            constraint_set = theozyme_builder(mechanism, ts_records)
            constraint_set.validate()

            # Stage 04 -- disposable, and cheap enough to resample freely.
            designs = backbone_adapter.run(constraint_set, workdir)
            results = screen_all(designs, constraint_set, product_margin=product_margin)

        except Exception as exc:  # surface, do not swallow: a dead mechanism is data
            runs.append(
                MechanismRun(
                    mechanism=mechanism,
                    ts_records=ts_records,
                    cache_hits=cache_hits,
                    warnings=warnings,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            continue

        runs.append(
            MechanismRun(
                mechanism=mechanism,
                ts_records=ts_records,
                cache_hits=cache_hits,
                constraint_set=constraint_set,
                designs=designs,
                results=results,
                warnings=warnings,
                error=error,
            )
        )

    return PipelineResult(reaction=reaction, runs=runs, store_stats=store.stats())
