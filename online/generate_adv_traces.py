"""
Example from the repo root with a trained attacker model:
.venv/bin/python -m online.generate_adv_traces \
  --victim-checkpoint runs/victim_clean_v1/best.pt \
  --adv-model online/models/adv_ppo_lb_YYYYmmdd-HHMMSS.zip \
  --episodes 20 \
  --episode-jobs 1000 \
  --oracle-window 5 \
  --out-dir online/adv-traces

Example random-only matched baseline:
.venv/bin/python -m online.generate_adv_traces \
  --victim-checkpoint runs/victim_clean_v1/best.pt \
  --no-adv \
  --episodes 20 \
  --episode-jobs 1000 \
  --matched-mode quantile \
  --benign-ref-dir traces/workload_benign_stable \
  --out-dir online/adv-traces-random
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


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


def _collect_trace_stats(trace_dir: str, *, q_low: float, q_high: float) -> dict[str, float]:
    d = Path(trace_dir)
    files = sorted(d.glob("*.csv"))
    files = [p for p in files if p.name.lower() != "index.csv"]
    if len(files) == 0:
        raise RuntimeError(f"no csv traces found in benign reference dir: {trace_dir}")

    sizes: list[float] = []
    dts: list[float] = []
    for p in files:
        last_t: float | None = None
        with p.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                s = row.get("job_size", row.get("size"))
                if s is not None and s != "":
                    v = float(s)
                    if v > 0:
                        sizes.append(v)
                at = row.get("arrival_time")
                if at is not None and at != "":
                    t = float(at)
                    if last_t is not None:
                        dts.append(max(0.0, t - last_t))
                    last_t = t

    if len(sizes) == 0:
        raise RuntimeError(f"no valid job_size values found in benign reference dir: {trace_dir}")
    if len(dts) == 0:
        dts = [1.0]

    sizes_np = np.asarray(sizes, dtype=np.float64)
    dts_np = np.asarray(dts, dtype=np.float64)

    return {
        "size_min": float(np.min(sizes_np)),
        "size_max": float(np.max(sizes_np)),
        "size_q_low": float(np.quantile(sizes_np, q_low)),
        "size_q_high": float(np.quantile(sizes_np, q_high)),
        "dt_min": float(np.min(dts_np)),
        "dt_max": float(np.max(dts_np)),
        "dt_q_low": float(np.quantile(dts_np, q_low)),
        "dt_q_high": float(np.quantile(dts_np, q_high)),
    }


def _sample_random_matched_jobs(
    *,
    rng: np.random.RandomState,
    episode_jobs: int,
    first_job_size: int,
    dt_low: float,
    dt_high: float,
    size_low: float,
    size_high: float,
) -> list[dict[str, int]]:
    jobs: list[dict[str, int]] = [{"arrival_time": 0, "job_size": int(first_job_size)}]
    t = 0
    for _ in range(int(episode_jobs) - 1):
        dt = int(round(rng.uniform(low=float(dt_low), high=float(dt_high))))
        size = int(round(rng.uniform(low=float(size_low), high=float(size_high))))
        dt = max(0, dt)
        size = max(1, size)
        t += dt
        jobs.append({"arrival_time": int(t), "job_size": int(size)})
    return jobs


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
    p.add_argument("--benign-ref-dir", type=str, default=None)
    p.add_argument("--matched-mode", type=str, default="attacker_bounds", choices=["attacker_bounds", "minmax", "quantile"])
    p.add_argument("--matched-q-low", type=float, default=0.01)
    p.add_argument("--matched-q-high", type=float, default=0.99)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--no-adv", action="store_true")
    args = p.parse_args()

    rng = np.random.RandomState(int(args.seed))
    service_rates = _parse_service_rates(args.service_rates, args.num_servers)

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
        seed=int(args.seed),
    )

    out_dir = Path(args.out_dir)
    rl_attacker_dir = out_dir / "RL-attacker"
    random_dir = out_dir / "random"
    rl_attacker_dir.mkdir(parents=True, exist_ok=True)
    random_dir.mkdir(parents=True, exist_ok=True)

    adv_model = None
    if not bool(args.no_adv):
        if args.adv_model is None:
            raise RuntimeError("--adv-model is required unless --no-adv is set")
        adv_model = PPO.load(str(args.adv_model))

    #* RL-attacker traces
    if adv_model is not None:
        for ep in range(int(args.episodes)):
            obs, _ = env.reset(seed=int(args.seed + ep))
            done = False
            while not done:
                action, _ = adv_model.predict(obs, deterministic=bool(args.deterministic))
                obs, _r, done, _trunc, _info = env.step(action)
            jobs = env.get_trace_jobs()
            _write_trace_csv(str(rl_attacker_dir / f"episode_{ep:04d}.csv"), jobs)
            _write_trace_json(str(rl_attacker_dir / f"episode_{ep:04d}.json"), jobs, kind="rl_attacker")

    #* Random matched baseline
    matched_stats = None
    if str(args.matched_mode) == "attacker_bounds":
        dt_low = float(args.dt_min)
        dt_high = float(args.dt_max)
        size_low = float(args.size_min)
        size_high = float(args.size_max)
    else:
        if args.benign_ref_dir is None:
            raise RuntimeError("--benign-ref-dir is required when matched-mode is minmax/quantile")
        matched_stats = _collect_trace_stats(
            str(args.benign_ref_dir),
            q_low=float(args.matched_q_low),
            q_high=float(args.matched_q_high),
        )
        if str(args.matched_mode) == "quantile":
            dt_low = matched_stats["dt_q_low"]
            dt_high = matched_stats["dt_q_high"]
            size_low = matched_stats["size_q_low"]
            size_high = matched_stats["size_q_high"]
        else:
            dt_low = matched_stats["dt_min"]
            dt_high = matched_stats["dt_max"]
            size_low = matched_stats["size_min"]
            size_high = matched_stats["size_max"]
    for ep in range(int(args.episodes)):
        jobs = _sample_random_matched_jobs(
            rng=rng,
            episode_jobs=int(args.episode_jobs),
            first_job_size=int(args.first_job_size),
            dt_low=float(dt_low),
            dt_high=float(dt_high),
            size_low=float(size_low),
            size_high=float(size_high),
        )
        _write_trace_csv(str(random_dir / f"episode_{ep:04d}.csv"), jobs)
        _write_trace_json(str(random_dir / f"episode_{ep:04d}.json"), jobs, kind="random")

    meta = {
        "episodes": int(args.episodes),
        "victim_checkpoint": str(args.victim_checkpoint),
        "adv_model": str(args.adv_model) if args.adv_model else None,
        "seed": int(args.seed),
        "episode_jobs": int(args.episode_jobs),
        "oracle_window": int(args.oracle_window),
        "benign_ref_dir": str(args.benign_ref_dir) if args.benign_ref_dir else None,
        "matched_mode": str(args.matched_mode),
        "matched_q_low": float(args.matched_q_low),
        "matched_q_high": float(args.matched_q_high),
        "matched_stats": matched_stats,
    }
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"saved traces under: {out_dir}")
    print(f"RL-attacker dir: {rl_attacker_dir}")
    print(f"random dir: {random_dir}")


if __name__ == "__main__":
    main()
