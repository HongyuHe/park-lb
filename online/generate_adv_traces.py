"""
Example from the repo root with a trained attacker model:
.venv/bin/python -m online.generate_adv_traces \
  --victim-checkpoint runs/victim_clean_v1/best.pt \
  --adv-model online/models/adv_ppo_lb_YYYYmmdd-HHMMSS.zip \
  --episodes 20 \
  --episode-jobs 1000 \
  --oracle-window 5 \
  --out-dir online/adv-traces
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from online.attacker_config import infer_include_last_gap


def _parse_service_rates(text: str | None, num_servers: int) -> list[float] | None:
    if text is None:
        return None
    vals = [float(x.strip()) for x in text.split(",") if x.strip()]
    if len(vals) != int(num_servers):
        raise ValueError("--service-rates must have exactly num_servers comma-separated values")
    return vals


def _write_trace_csv(path: str, jobs: list[dict[str, int]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["job_id", "arrival_time", "job_size"])
        writer.writeheader()
        for i, j in enumerate(jobs):
            writer.writerow({
                "job_id": int(i),
                "arrival_time": int(j["arrival_time"]),
                "job_size": int(j["job_size"]),
            })


def _write_trace_json(path: str, jobs: list[dict[str, int]], kind: str) -> None:
    payload = {
        "kind": kind,
        "num_jobs": int(len(jobs)),
        "jobs": [{"arrival_time": int(x["arrival_time"]), "job_size": int(x["job_size"])} for x in jobs],
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    try:
        from stable_baselines3 import PPO
    except Exception as e:
        raise RuntimeError("Missing dependency: install stable-baselines3 to generate traces") from e

    from online.attacker_env import OnlineTraceAttackerEnv

    p = argparse.ArgumentParser(description="Generate adversarial workload traces with trained RL attacker")
    p.add_argument("--victim-checkpoint", type=str, required=True)
    p.add_argument("--adv-model", type=str, default=None)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--num-servers", type=int, default=10)
    p.add_argument("--service-rates", type=str, default=None)
    p.add_argument("--episode-jobs", type=int, default=1000)
    p.add_argument("--obs-high", type=float, default=500000.0)
    p.add_argument("--dt-min", type=float, default=1.0)
    p.add_argument("--dt-max", type=float, default=500.0)
    p.add_argument("--size-min", type=float, default=10.0)
    p.add_argument("--size-max", type=float, default=5000.0)
    p.add_argument("--first-job-size", type=int, default=100)
    p.add_argument("--oracle-window", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default="online/adv-traces")
    p.add_argument("--deterministic", action="store_true")
    args = p.parse_args()

    service_rates = _parse_service_rates(args.service_rates, args.num_servers)

    include_last_gap = bool(infer_include_last_gap(str(args.adv_model), default=True)) if args.adv_model is not None else True

    env = OnlineTraceAttackerEnv(
        victim_checkpoint=str(args.victim_checkpoint),
        num_servers=int(args.num_servers),
        service_rates=service_rates,
        episode_jobs=int(args.episode_jobs),
        obs_high=float(args.obs_high),
        dt_min=float(args.dt_min),
        dt_max=float(args.dt_max),
        size_min=float(args.size_min),
        size_max=float(args.size_max),
        first_job_size=int(args.first_job_size),
        oracle_window_len=int(args.oracle_window),
        compute_oracle_gap=False,
        include_last_gap=bool(include_last_gap),
        seed=int(args.seed),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.adv_model is None:
        raise RuntimeError("--adv-model is required")
    adv_model = PPO.load(str(args.adv_model))

    for ep in range(int(args.episodes)):
        obs, _ = env.reset(seed=int(args.seed + ep))
        done = False
        while not done:
            action, _ = adv_model.predict(obs, deterministic=bool(args.deterministic))
            obs, _r, done, _trunc, _info = env.step(action)
        jobs = env.get_trace_jobs()
        _write_trace_csv(str(out_dir / f"episode_{ep:04d}.csv"), jobs)
        _write_trace_json(str(out_dir / f"episode_{ep:04d}.json"), jobs, kind="rl_attacker")

    meta = {
        "episodes": int(args.episodes),
        "victim_checkpoint": str(args.victim_checkpoint),
        "adv_model": str(args.adv_model) if args.adv_model else None,
        "include_last_gap": bool(include_last_gap),
        "seed": int(args.seed),
        "episode_jobs": int(args.episode_jobs),
        "oracle_window": int(args.oracle_window),
        "deterministic": bool(args.deterministic),
        "num_servers": int(args.num_servers),
        "service_rates": service_rates,
        "obs_high": float(args.obs_high),
        "dt_min": float(args.dt_min),
        "dt_max": float(args.dt_max),
        "size_min": float(args.size_min),
        "size_max": float(args.size_max),
        "first_job_size": int(args.first_job_size),
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"saved traces under: {out_dir}")


if __name__ == "__main__":
    main()
