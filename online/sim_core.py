from __future__ import annotations

import csv
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class Job:
    size: int
    arrival_time: int
    server: "Server | None" = None
    start_time: int = -1
    finish_time: int = -1


@dataclass(frozen=True)
class KStepOracleResult:
    reward: float
    actions: tuple[int, ...]
    horizon: int


class Server:
    def __init__(self, server_id: int, service_rate: float, curr_time_ref: list[int]) -> None:
        self.server_id = int(server_id)
        self.service_rate = float(service_rate)
        self.curr_time_ref = curr_time_ref
        self.queue: deque[Job] = deque()
        self.curr_job: Job | None = None

    def reset(self) -> None:
        self.queue.clear()
        self.curr_job = None

    def clone(self, curr_time_ref: list[int], job_map: dict[int, Job]) -> "Server":
        cloned = Server(self.server_id, self.service_rate, curr_time_ref)
        for job in self.queue:
            cloned_job = _clone_job(job, job_map)
            cloned_job.server = cloned
            cloned.queue.append(cloned_job)
        if self.curr_job is not None:
            cloned.curr_job = _clone_job(self.curr_job, job_map)
            cloned.curr_job.server = cloned
        return cloned

    @property
    def curr_time(self) -> int:
        return int(self.curr_time_ref[0])

    def schedule(self, job: Job) -> None:
        self.queue.append(job)
        job.server = self

    def process(self) -> Job | None:
        if self.curr_job is None and len(self.queue) > 0:
            job = self.queue.popleft()
            duration = max(1, int(job.size / self.service_rate))
            job.start_time = int(self.curr_time)
            job.finish_time = int(self.curr_time + duration)
            self.curr_job = job
            return job
        return None


def _clone_job(job: Job, job_map: dict[int, Job]) -> Job:
    key = int(id(job))
    if key not in job_map:
        job_map[key] = Job(
            size=int(job.size),
            arrival_time=int(job.arrival_time),
            server=None,
            start_time=int(job.start_time),
            finish_time=int(job.finish_time),
        )
    return job_map[key]


class LoadBalanceSystem:
    """A controllable load-balance simulator that accepts external job arrivals."""

    def __init__(
        self,
        service_rates: list[float],
        obs_high: float = 500000.0,
        reward_time_scale: float = 1000.0,
    ) -> None:
        self.service_rates = [float(x) for x in service_rates]
        self.num_servers = len(self.service_rates)
        self.obs_high = float(obs_high)
        self.reward_time_scale = float(reward_time_scale)
        if self.reward_time_scale <= 0:
            raise ValueError("reward_time_scale must be positive")

        self._curr_time_ref = [0]
        self.servers = [Server(i, self.service_rates[i], self._curr_time_ref) for i in range(self.num_servers)]
        self.timeline: list[tuple[int, int, Any]] = []
        self._event_counter = 0
        self.incoming_job: Job | None = None
        self.finished_jobs = 0

    @property
    def curr_time(self) -> int:
        return int(self._curr_time_ref[0])

    def _push_event(self, t: int, obj: Any) -> None:
        import heapq

        heapq.heappush(self.timeline, (int(t), int(self._event_counter), obj))
        self._event_counter += 1

    def _pop_event(self) -> tuple[int, Any]:
        import heapq

        t, _eid, obj = heapq.heappop(self.timeline)
        return int(t), obj

    def clone(self) -> "LoadBalanceSystem":
        cloned = LoadBalanceSystem(
            service_rates=list(self.service_rates),
            obs_high=float(self.obs_high),
            reward_time_scale=float(self.reward_time_scale),
        )
        cloned._curr_time_ref[0] = int(self.curr_time)
        cloned._event_counter = int(self._event_counter)
        cloned.finished_jobs = int(self.finished_jobs)

        job_map: dict[int, Job] = {}
        cloned.servers = [server.clone(cloned._curr_time_ref, job_map) for server in self.servers]

        if self.incoming_job is not None:
            cloned.incoming_job = _clone_job(self.incoming_job, job_map)
            if self.incoming_job.server is not None:
                cloned.incoming_job.server = cloned.servers[int(self.incoming_job.server.server_id)]
        else:
            cloned.incoming_job = None

        cloned.timeline = []
        for t, eid, obj in self.timeline:
            if isinstance(obj, Job):
                cloned_obj = _clone_job(obj, job_map)
                if obj.server is not None:
                    cloned_obj.server = cloned.servers[int(obj.server.server_id)]
            else:
                cloned_obj = obj
            cloned.timeline.append((int(t), int(eid), cloned_obj))
        return cloned

    def reset(self, *, first_job_size: int, first_arrival_time: int = 0) -> np.ndarray:
        self._curr_time_ref[0] = int(first_arrival_time)
        self.timeline = []
        self._event_counter = 0
        for s in self.servers:
            s.reset()
        self.incoming_job = Job(size=int(first_job_size), arrival_time=int(first_arrival_time))
        self.finished_jobs = 0
        return self.observe()

    def observe(self) -> np.ndarray:
        obs_arr: list[float] = []
        for s in self.servers:
            load = float(sum(j.size for j in s.queue))
            if s.curr_job is not None:
                load += float(max(0, s.curr_job.finish_time - self.curr_time))
            obs_arr.append(min(load, self.obs_high))
        if self.incoming_job is None:
            obs_arr.append(0.0)
        else:
            obs_arr.append(min(float(self.incoming_job.size), self.obs_high))
        return np.asarray(obs_arr, dtype=np.float32)

    def dispatch(
        self,
        action: int,
        *,
        next_arrival_dt: int | None,
        next_job_size: int | None,
    ) -> tuple[np.ndarray, float, bool, dict[str, float | int]]:
        if self.incoming_job is None:
            raise RuntimeError("dispatch called without incoming job")
        act = int(action)
        if act < 0 or act >= self.num_servers:
            raise ValueError(f"invalid action {action}")

        self.servers[act].schedule(self.incoming_job)
        running = self.servers[act].process()
        if running is not None:
            self._push_event(running.finish_time, running)
        self.incoming_job = None

        if next_arrival_dt is not None:
            if next_job_size is None:
                raise ValueError("next_job_size required when next_arrival_dt is set")
            self._push_event(self.curr_time + int(next_arrival_dt), int(next_job_size))

        reward = 0.0

        while len(self.timeline) > 0:
            new_time, obj = self._pop_event()

            num_active_jobs = 0
            for s in self.servers:
                num_active_jobs += len(s.queue)
                if s.curr_job is not None and s.curr_job.finish_time >= self.curr_time:
                    num_active_jobs += 1
            elapsed_time = float(new_time - self.curr_time) / float(self.reward_time_scale)
            reward -= float(elapsed_time * num_active_jobs)
            self._curr_time_ref[0] = int(new_time)

            if isinstance(obj, int):
                self.incoming_job = Job(size=int(obj), arrival_time=self.curr_time)
                break

            if isinstance(obj, Job):
                self.finished_jobs += 1
                job = obj
                if job.server is not None and job.server.curr_job == job:
                    job.server.curr_job = None
                    nxt = job.server.process()
                    if nxt is not None:
                        self._push_event(nxt.finish_time, nxt)
                continue

            raise RuntimeError("unknown event type")

        done = (len(self.timeline) == 0) and (self.incoming_job is None)
        obs = self.observe()
        info = {
            "curr_time": int(self.curr_time),
            "num_finished_jobs": int(self.finished_jobs),
        }
        return obs, float(reward), bool(done), info


def oracle_action_for_obs(obs: np.ndarray, service_rates: list[float]) -> int:
    num_servers = len(service_rates)
    incoming_size = float(obs[num_servers])
    best_idx = 0
    best_eta = float("inf")
    for i in range(num_servers):
        backlog_proxy = float(obs[i])
        eta = (backlog_proxy + incoming_size) / float(service_rates[i])
        if eta < best_eta:
            best_eta = eta
            best_idx = i
    return int(best_idx)


def exact_k_step_oracle_reward(
    *,
    snapshot: LoadBalanceSystem,
    future_arrivals: list[tuple[int | None, int | None]],
    num_servers: int | None = None,
) -> KStepOracleResult:
    horizon = int(len(future_arrivals))
    if horizon <= 0:
        return KStepOracleResult(reward=0.0, actions=tuple(), horizon=0)

    action_count = int(num_servers if num_servers is not None else snapshot.num_servers)
    if action_count <= 0:
        raise ValueError("num_servers must be positive")

    best_reward = float("-inf")
    best_actions: tuple[int, ...] | None = None

    def dfs(depth: int, system: LoadBalanceSystem, total_reward: float, actions: tuple[int, ...]) -> None:
        nonlocal best_reward, best_actions

        if depth >= horizon:
            if best_actions is None or float(total_reward) > float(best_reward):
                best_reward = float(total_reward)
                best_actions = tuple(actions)
            return

        if best_actions is not None and float(total_reward) <= float(best_reward):
            return

        next_arrival_dt, next_job_size = future_arrivals[int(depth)]
        for act in range(action_count):
            branch = system.clone()
            try:
                _obs, reward, done, _info = branch.dispatch(
                    int(act),
                    next_arrival_dt=next_arrival_dt,
                    next_job_size=next_job_size,
                )
            except RuntimeError:
                continue
            if bool(done) and int(depth) < horizon - 1:
                continue
            dfs(
                int(depth) + 1,
                branch,
                float(total_reward) + float(reward),
                actions + (int(act),),
            )

    dfs(0, snapshot.clone(), 0.0, tuple())
    if best_actions is None:
        raise RuntimeError("no valid action sequence found for K-step oracle")
    return KStepOracleResult(reward=float(best_reward), actions=tuple(best_actions), horizon=horizon)


def parse_job_trace(path: str) -> list[dict[str, int]]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"trace not found: {path}")
    if p.suffix.lower() == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        rows = obj.get("jobs", [])
        if not isinstance(rows, list):
            raise ValueError(f"invalid jobs in {path}")
        jobs = []
        for row in rows:
            at = int(row.get("arrival_time", 0))
            js = int(row.get("job_size", row.get("size", 0)))
            if js <= 0:
                continue
            jobs.append({"arrival_time": at, "job_size": js})
        jobs.sort(key=lambda x: int(x["arrival_time"]))
        return jobs

    if p.suffix.lower() != ".csv":
        raise ValueError(f"unsupported trace suffix: {p.suffix}")

    jobs = []
    t = 0
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"missing header in csv trace: {path}")
        cols = {c.strip().lower() for c in reader.fieldnames}
        has_abs = "arrival_time" in cols
        has_dt = "dt" in cols
        if (not has_abs) and (not has_dt):
            raise ValueError(f"csv trace must contain arrival_time or dt: {path}")
        for row in reader:
            size_raw = row.get("job_size", row.get("size"))
            if size_raw is None:
                continue
            size = int(float(size_raw))
            if size <= 0:
                continue
            if has_abs:
                at = int(float(row.get("arrival_time", 0)))
            else:
                t += int(float(row.get("dt", 0)))
                at = int(t)
            jobs.append({"arrival_time": at, "job_size": int(size)})
    jobs.sort(key=lambda x: int(x["arrival_time"]))
    return jobs


def evaluate_victim_vs_oracle_on_jobs(
    *,
    jobs: list[dict[str, int]],
    victim_action_fn,
    service_rates: list[float],
    obs_high: float = 500000.0,
) -> dict[str, float | int]:
    if len(jobs) == 0:
        raise ValueError("jobs must be non-empty")

    jobs_sorted = sorted(jobs, key=lambda x: int(x["arrival_time"]))
    first_t = int(jobs_sorted[0]["arrival_time"])

    victim_sys = LoadBalanceSystem(service_rates=service_rates, obs_high=obs_high)
    oracle_sys = LoadBalanceSystem(service_rates=service_rates, obs_high=obs_high)

    victim_obs = victim_sys.reset(first_job_size=int(jobs_sorted[0]["job_size"]), first_arrival_time=first_t)
    oracle_obs = oracle_sys.reset(first_job_size=int(jobs_sorted[0]["job_size"]), first_arrival_time=first_t)

    total_victim = 0.0
    total_oracle = 0.0

    n = len(jobs_sorted)
    for i in range(n):
        next_dt: int | None
        next_size: int | None
        if i < n - 1:
            next_dt = int(jobs_sorted[i + 1]["arrival_time"]) - int(jobs_sorted[i]["arrival_time"])
            next_dt = max(0, int(next_dt))
            next_size = int(jobs_sorted[i + 1]["job_size"])
        else:
            next_dt = None
            next_size = None

        victim_act = int(victim_action_fn(victim_obs))
        oracle_act = int(oracle_action_for_obs(oracle_obs, service_rates))

        victim_obs, victim_rew, _done_v, _info_v = victim_sys.dispatch(
            victim_act, next_arrival_dt=next_dt, next_job_size=next_size
        )
        oracle_obs, oracle_rew, _done_o, _info_o = oracle_sys.dispatch(
            oracle_act, next_arrival_dt=next_dt, next_job_size=next_size
        )

        total_victim += float(victim_rew)
        total_oracle += float(oracle_rew)

    gap = float(total_oracle - total_victim)
    return {
        "num_jobs": int(n),
        "victim_total_reward": float(total_victim),
        "oracle_total_reward": float(total_oracle),
        "oracle_gap": float(gap),
        "victim_reward_per_job": float(total_victim / max(1, n)),
        "oracle_reward_per_job": float(total_oracle / max(1, n)),
        "oracle_gap_per_job": float(gap / max(1, n)),
    }
