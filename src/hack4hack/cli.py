"""Command-line interface for running Hack4Hack Factory Doctor evaluation iterations."""

from __future__ import annotations

import argparse
from typing import Callable

from hack4hack import pipeline


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run Factory Doctor ML evaluation iterations (1-4 or all)."
    )
    parser.add_argument(
        "--iter",
        required=True,
        choices=("1", "2", "3", "4", "all"),
        help="Iteration number to run ('1', '2', '3', '4', or 'all').",
    )
    args = parser.parse_args(argv)

    runners: dict[str, Callable[[], object]] = {}
    for k in ("1", "2", "3", "4"):
        fn_name = f"run_iteration_{k}"
        if hasattr(pipeline, fn_name):
            runners[k] = getattr(pipeline, fn_name)

    if args.iter == "all":
        for k in ("1", "2", "3", "4"):
            if k not in runners:
                raise NotImplementedError(f"Iteration {k} is not implemented yet.")
            runners[k]()
    else:
        if args.iter not in runners:
            raise NotImplementedError(f"Iteration {args.iter} is not implemented yet.")
        runners[args.iter]()


if __name__ == "__main__":
    main()
