"""Process-parallel environments. Physics and rendering are CPU-bound, so each env gets a worker
process and the caller batches policy inference across them."""

from __future__ import annotations

import multiprocessing as mp
from multiprocessing.connection import Connection
from typing import Self

import numpy as np


def _worker(conn: Connection, task: str, image_size: int, max_steps: int) -> None:
    from shiftbench.envs.env import TabletopEnv
    from shiftbench.envs.shifts import get_shift

    env = TabletopEnv(task, image_size=image_size, max_steps=max_steps)
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "reset":
                seed, shift = payload
                conn.send(env.reset(seed, get_shift(shift)))
            elif cmd == "step":
                conn.send(env.step(payload))
            elif cmd == "frame":
                conn.send(env.render(*payload))
            elif cmd == "close":
                break
    finally:
        env.close()
        conn.close()


class VecEnv:
    def __init__(self, task: str, n_envs: int, image_size: int = 96, max_steps: int = 150):
        ctx = mp.get_context("spawn")
        self.conns: list[Connection] = []
        self.procs = []
        for _ in range(n_envs):
            parent, child = ctx.Pipe()
            proc = ctx.Process(
                target=_worker, args=(child, task, image_size, max_steps), daemon=True
            )
            proc.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(proc)

    def __len__(self) -> int:
        return len(self.conns)

    def reset(self, ids: list[int], seeds: list[int], shift: str) -> list[dict]:
        for i, seed in zip(ids, seeds):
            self.conns[i].send(("reset", (seed, shift)))
        return [self.conns[i].recv() for i in ids]

    def step(self, ids: list[int], actions: np.ndarray) -> list[tuple[dict, bool, bool]]:
        for i, action in zip(ids, actions):
            self.conns[i].send(("step", action))
        return [self.conns[i].recv() for i in ids]

    def frame(self, i: int, camera: str, size: int) -> np.ndarray:
        self.conns[i].send(("frame", (camera, size)))
        return self.conns[i].recv()

    def close(self) -> None:
        for conn in self.conns:
            try:
                conn.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for proc in self.procs:
            proc.join(timeout=5)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
