from __future__ import annotations

import argparse
import json
import os
from datetime import datetime


def _parse_service_rates(text: str | None, num_servers: int) -> list[float] | None:
    if text is None:
        return None
    vals = [float(x.strip()) for x in text.split(",") if x.strip()]
    if len(vals) != int(num_servers):
        raise ValueError("--service-rates must have exactly num_servers comma-separated values")
    return vals


def main() -> None:
    try:
        from stable_baselines3 import PPO
    except Exception as e:
        raise RuntimeError("Missing dependency: install stable-baselines3 to train attacker") from e

    from online.attacker_env import OnlineTraceAttackerEnv

    p = argparse.ArgumentParser(description="Train PPO attacker to generate challenging load-balance traces")
    p.add_argument("--victim-checkpoint", type=str, required=True)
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

    p.add_argument("--total-timesteps", type=int, default=300000)
    p.add_argument("--n-steps", type=int, default=20480)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default="online/models")
    args = p.parse_args()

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

    model = PPO(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        seed=int(args.seed),
        n_steps=int(args.n_steps),
        batch_size=int(args.batch_size),
        learning_rate=float(args.learning_rate),
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.0,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    model_path = os.path.join(args.out_dir, f"adv_ppo_lb_{stamp}.zip")
    cfg_path = os.path.join(args.out_dir, f"adv_ppo_lb_{stamp}.config.json")

    model.learn(total_timesteps=int(args.total_timesteps))
    model.save(model_path)

    payload = {
        "created_at": stamp,
        "victim_checkpoint": str(args.victim_checkpoint),
        "num_servers": int(args.num_servers),
        "service_rates": service_rates,
        "episode_jobs": int(args.episode_jobs),
        "obs_high": float(args.obs_high),
        "dt_min": float(args.dt_min),
        "dt_max": float(args.dt_max),
        "size_min": float(args.size_min),
        "size_max": float(args.size_max),
        "first_job_size": int(args.first_job_size),
        "oracle_window": int(args.oracle_window),
        "total_timesteps": int(args.total_timesteps),
        "n_steps": int(args.n_steps),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.learning_rate),
        "seed": int(args.seed),
        "model_path": str(model_path),
    }
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"saved attacker model: {model_path}")
    print(f"saved config: {cfg_path}")


if __name__ == "__main__":
    main()
