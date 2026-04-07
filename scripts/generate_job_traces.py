#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate benign workload traces for load-balance env.")
    p.add_argument("--out-dir", type=str, required=True, help="Output directory")
    p.add_argument("--num-traces", type=int, default=100, help="How many traces to generate")
    p.add_argument("--num-jobs", type=int, default=1000, help="Jobs per trace")
    p.add_argument("--job-interval", type=float, default=55.0, help="Exponential inter-arrival mean")
    p.add_argument("--job-size-pareto-shape", type=float, default=1.5, help="Pareto shape")
    p.add_argument("--job-size-pareto-scale", type=float, default=100.0, help="Pareto scale")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument(
        "--time-mode",
        type=str,
        default="absolute",
        choices=["absolute", "delta"],
        help="CSV time column format: absolute arrival_time or delta dt",
    )
    return p.parse_args()


def sample_jobs(
    rng: np.random.Generator,
    num_jobs: int,
    job_interval: float,
    pareto_shape: float,
    pareto_scale: float,
) -> list[dict[str, int]]:
    jobs: list[dict[str, int]] = []
    t = 0
    for i in range(int(num_jobs)):
        dt = int(rng.exponential(job_interval))
        size = int((rng.pareto(pareto_shape) + 1.0) * pareto_scale)
        t += max(0, dt)
        jobs.append(
            {
                "job_id": int(i),
                "arrival_time": int(t),
                "dt": int(max(0, dt)),
                "job_size": int(max(1, size)),
            }
        )
    return jobs


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    index_rows: list[dict[str, str | int]] = []

    for i in range(int(args.num_traces)):
        trace_id = f"trace_{i:05d}"
        jobs = sample_jobs(
            rng=rng,
            num_jobs=int(args.num_jobs),
            job_interval=float(args.job_interval),
            pareto_shape=float(args.job_size_pareto_shape),
            pareto_scale=float(args.job_size_pareto_scale),
        )

        csv_path = out_dir / f"{trace_id}.csv"
        json_path = out_dir / f"{trace_id}.json"

        with csv_path.open("w", newline="", encoding="utf-8") as f:
            if args.time_mode == "absolute":
                fieldnames = ["job_id", "arrival_time", "job_size"]
            else:
                fieldnames = ["job_id", "dt", "job_size"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for j in jobs:
                if args.time_mode == "absolute":
                    writer.writerow(
                        {
                            "job_id": j["job_id"],
                            "arrival_time": j["arrival_time"],
                            "job_size": j["job_size"],
                        }
                    )
                else:
                    writer.writerow(
                        {
                            "job_id": j["job_id"],
                            "dt": j["dt"],
                            "job_size": j["job_size"],
                        }
                    )

        payload = {
            "trace_id": trace_id,
            "num_jobs": int(args.num_jobs),
            "job_interval": float(args.job_interval),
            "job_size_pareto_shape": float(args.job_size_pareto_shape),
            "job_size_pareto_scale": float(args.job_size_pareto_scale),
            "jobs": [
                {
                    "job_id": j["job_id"],
                    "arrival_time": j["arrival_time"],
                    "job_size": j["job_size"],
                }
                for j in jobs
            ],
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        index_rows.append(
            {
                "trace_id": trace_id,
                "csv_path": csv_path.name,
                "json_path": json_path.name,
                "num_jobs": int(args.num_jobs),
            }
        )

    index_path = out_dir / "index.csv"
    with index_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["trace_id", "csv_path", "json_path", "num_jobs"])
        writer.writeheader()
        writer.writerows(index_rows)

    print(f"Generated {args.num_traces} workload traces in: {out_dir}")
    print(f"Index: {index_path}")


if __name__ == "__main__":
    main()
