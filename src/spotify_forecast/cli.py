"""Command-line entry points for resource-bounded profiling and baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .evaluation import freeze_evaluation_plan, run_development_benchmark
from .profiling import profile_dataset


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="spotify-forecast")
    commands = parser.add_subparsers(dest="command", required=True)

    profile = commands.add_parser("profile", help="profile a CSV in bounded chunks")
    profile.add_argument("--source", required=True, type=Path)
    profile.add_argument("--output-dir", required=True, type=Path)
    profile.add_argument("--mode", choices=("smoke", "full"), default="full")
    profile.add_argument("--max-rows", type=int, default=10_000)
    profile.add_argument("--chunk-rows", type=int, default=2_000)

    freeze = commands.add_parser(
        "freeze", help="freeze date windows and market scope from structural coverage"
    )
    freeze.add_argument("--profile", required=True, type=Path)
    freeze.add_argument("--output-dir", required=True, type=Path)

    benchmark = commands.add_parser(
        "benchmark", help="evaluate persistence baselines on frozen development dates"
    )
    benchmark.add_argument("--profile", required=True, type=Path)
    benchmark.add_argument("--config", required=True, type=Path)
    benchmark.add_argument("--output-dir", required=True, type=Path)
    return parser


def main() -> None:
    arguments = _parser().parse_args()
    if arguments.command == "profile":
        profile = profile_dataset(
            arguments.source,
            arguments.output_dir,
            mode=arguments.mode,
            max_rows=arguments.max_rows,
            chunk_rows=arguments.chunk_rows,
        )
        print(
            json.dumps(
                {
                    "profile_file": profile["profile_file"],
                    "mode": profile["mode"],
                    "complete_scan": profile["complete_scan"],
                    "rows_scanned": profile["scan"]["rows_scanned"],
                    "invalid_records": profile["scan"]["invalid_records"],
                    "duplicate_extra_rows": profile["duplicates"][
                        "duplicate_extra_rows"
                    ],
                    "benchmark_blockers": profile["benchmark_blockers"],
                },
                indent=2,
            )
        )
    elif arguments.command == "freeze":
        plan, manifest = freeze_evaluation_plan(
            arguments.profile, arguments.output_dir
        )
        print(
            json.dumps(
                {
                    "configuration_id": plan["configuration_id"],
                    "markets": plan["market_scope"],
                    "development_periods": [
                        {
                            "name": item["name"],
                            "start": item["start"],
                            "end": item["end"],
                        }
                        for item in plan["development_periods"]
                    ],
                    "final_holdout": {
                        "start": plan["final_holdout"]["start"],
                        "end": plan["final_holdout"]["end"],
                        "evaluated": False,
                    },
                    "benchmark_eligible": plan["benchmark_eligibility"]["eligible"],
                    "benchmark_blockers": plan["benchmark_eligibility"]["blockers"],
                    "manifest_periods": len(manifest["date_accounting"]),
                },
                indent=2,
            )
        )
    else:
        metrics = run_development_benchmark(
            arguments.profile, arguments.config, arguments.output_dir
        )
        print(
            json.dumps(
                {
                    "development_dates_evaluated": metrics[
                        "development_dates_evaluated"
                    ],
                    "holdout_dates_evaluated": metrics["holdout_dates_evaluated"],
                    "candidate_prediction_rows_saved": metrics[
                        "candidate_prediction_rows_saved"
                    ],
                    "runtime_seconds": metrics["runtime_seconds"],
                    "prediction_file": metrics["prediction_file"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
