#!/usr/bin/env python3
"""Fill a job bundle's outputs/ with fabricated designs, for testing steps 4-5.

Scaffolding needs a GPU. Recovering the catalytic positions from the .trb
files and screening do not, and this makes it possible to exercise both
without one:

    python3 -m rxn2backbone bundle zinc_hydrolase
    python3 tools/fake_stage04.py jobs/zinc_hydrolase
    cd jobs/zinc_hydrolase
    python3 -m rxn2backbone positions --trb-dir outputs/backbones \\
        --constraints inputs/constraints.json --out outputs/catalytic_positions.json
    python3 screen.py --designs outputs/backbones --predictions outputs/predictions \\
        --positions outputs/catalytic_positions.json --out outputs/screen \\
        --product-margin 3.0

Nothing here predicts anything. See the FABRICATED.md it writes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rxn2backbone.examples import EXAMPLES  # noqa: E402
from rxn2backbone.fake import write_fake_output  # noqa: E402
from rxn2backbone.types import constraint_set_from_dict  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_dir", help="a bundle directory from `rxn2backbone bundle`")
    parser.add_argument("--example", choices=sorted(EXAMPLES))
    parser.add_argument(
        "--constraints", help="default: <job_dir>/inputs/constraints.json"
    )
    args = parser.parse_args(argv)

    path = args.constraints or os.path.join(args.job_dir, "inputs", "constraints.json")
    if args.example:
        _, builder = EXAMPLES[args.example]
        cs = builder()
    elif os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            cs = constraint_set_from_dict(json.load(fh))
    else:
        print(
            f"error: {path} not found; pass --example or --constraints",
            file=sys.stderr,
        )
        return 2

    cases = write_fake_output(cs, args.job_dir)
    print(f"wrote {len(cases)} fabricated design(s) to {args.job_dir}/outputs/")
    for case in cases:
        print(f"  {case.design_id}  {case.description}")
    print(
        "\nAll of it is invented -- see outputs/FABRICATED.md. "
        "Now run steps 4 and 5 of run.sh."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
