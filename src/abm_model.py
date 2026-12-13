"""Agent-based model of the bottleneck in Mesa: a collision-free speed model with one agent per person.

Every agent walks towards the neck entrance. Its direction is bent away from close neighbours, its speed
depends on the free distance to the next person in front. It brakes at once but speeds up gradually. If two
people block each other, the one closer to the entrance goes first. All agents are updated at the same time from the
same state, so the order of the agents does not matter. One step is one video frame (1/25 s).
"""

from dataclasses import dataclass
from typing import Optional

import mesa
import numpy as np
import pandas as pd

DT = 1.0 / 25.0
EXIT_X = 2.0


@dataclass(frozen=True)
class Params:
    free_speed: float = 1.2
    time_gap: float = 0.8
    body: float = 0.32
    repulsion: float = 3.0
    reach: float = 0.1
    noise: float = 0.1
    speed_spread: float = 0.1
    relax_time: float = 0.5


class Pedestrian(mesa.Agent):
    """One person. Position and speed live in the arrays of the model at index `slot`."""

    def __init__(self, model: "BottleneckModel", slot: int, person: int, start_frame: int, free_speed: float):
        super().__init__(model)
        self.slot = slot
        self.person = person
        self.start_frame = start_frame
        model.free_speed[slot] = free_speed

    @property
    def position(self) -> np.ndarray:
        return self.model.xy[self.slot]

    def enter(self) -> None:
        if self.model.frame == self.start_frame:
            self.model.active[self.slot] = True

    def leave_if_out(self) -> None:
        if self.model.active[self.slot] and self.position[0] >= EXIT_X:
            self.model.active[self.slot] = False
            self.remove()


class BottleneckModel(mesa.Model):
    """Open area for x < 0, a neck of the given width for 0 <= x <= length, open area behind it."""

    def __init__(self, start: pd.DataFrame, width: float, length: float, params: Params = Params(),
                 rng: Optional[int] = None):
        super().__init__(rng=rng)
        self.width, self.length, self.p = width, length, params
        n = len(start)
        self.xy = start[["x", "y"]].to_numpy(dtype=float).copy()
        self.person_ids = start["id"].to_numpy()
        self.free_speed = np.zeros(n)
        self.speed = np.zeros(n)
        self.active = np.zeros(n, dtype=bool)
        self.frame = 0
        self.log = []
        speeds = np.clip(self.rng.normal(params.free_speed, params.speed_spread, n), 0.3, None)
        for slot, (row, speed) in enumerate(zip(start.itertuples(), speeds)):
            Pedestrian(self, slot, int(row.id), int(row.frame), float(speed))
        self.agents.do("enter")
        self._record()

    def _record(self) -> None:
        idx = np.flatnonzero(self.active)
        self.log.append(np.column_stack([np.full(len(idx), self.frame), self.person_ids[idx], self.xy[idx]]))

    def _goal_direction(self, pos: np.ndarray) -> np.ndarray:
        half = max(self.width / 2 - self.p.body / 2, 0.01)
        goal = np.column_stack([np.full(len(pos), 0.1), np.clip(pos[:, 1], -half, half)])
        e = goal - pos
        e[pos[:, 0] >= 0.0] = (1.0, 0.0)
        return e / np.linalg.norm(e, axis=1, keepdims=True)

    def _velocity(self, pos: np.ndarray, idx: np.ndarray) -> np.ndarray:
        p = self.p
        diff = pos[None, :, :] - pos[:, None, :]
        dist = np.hypot(diff[..., 0], diff[..., 1])
        np.fill_diagonal(dist, np.inf)
        unit = diff / np.maximum(dist, 1e-6)[..., None]
        push = p.repulsion * np.exp(np.minimum((p.body - dist) / p.reach, 1.0))
        e = self._goal_direction(pos) - np.einsum("ij,ijk->ik", push, unit)
        e += self.rng.normal(0.0, p.noise, e.shape)
        e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-6)

        ahead = np.einsum("ik,ijk->ij", e, unit)
        side = np.abs(e[:, None, 0] * diff[..., 1] - e[:, None, 1] * diff[..., 0])
        in_front = (ahead > 0.0) & (side < p.body)
        to_door = np.where(pos[:, 0] < 0.0, np.hypot(pos[:, 0], pos[:, 1]), -pos[:, 0])
        in_front &= ~(in_front.T & (to_door[:, None] < to_door[None, :]))
        gap = np.where(in_front, dist, np.inf).min(axis=1) - p.body
        before, wish = self.speed[idx], self.free_speed[idx]
        faster = before + (wish - before) * DT / p.relax_time
        speed = np.clip(gap / p.time_gap, 0.0, np.maximum(faster, 0.0))
        self.speed[idx] = speed
        return e * speed[:, None]

    def _keep_out_of_walls(self, pos: np.ndarray) -> np.ndarray:
        """Push every body (a disc) out of the front wall, the two neck corners and the neck walls."""
        r, half = self.p.body / 2, self.width / 2
        x, y = pos[:, 0].copy(), pos[:, 1].copy()
        in_neck = (x >= 0.0) & (x < self.length) & (np.abs(y) <= half)
        y[in_neck] = np.clip(y[in_neck], -max(half - r, 0.0), max(half - r, 0.0))
        at_wall = (np.abs(y) > half) & (x > -r) & (x < r)
        x[at_wall] = -r
        corner_y = np.where(y >= 0.0, half, -half)
        dist = np.hypot(x, y - corner_y)
        at_corner = (x < 0.0) & (np.abs(y) <= half) & (dist < r)
        scale = r / np.maximum(dist[at_corner], 1e-6)
        x[at_corner] *= scale
        y[at_corner] = corner_y[at_corner] + (y[at_corner] - corner_y[at_corner]) * scale
        return np.column_stack([x, y])

    def step(self) -> None:
        idx = np.flatnonzero(self.active)
        if len(idx):
            old = self.xy[idx]
            self.xy[idx] = self._keep_out_of_walls(old + DT * self._velocity(old, idx))
        self.frame += 1
        self.agents.do("leave_if_out")
        self.agents.do("enter")
        self._record()

    def run(self, max_frames: int) -> pd.DataFrame:
        """Run until everybody is out or max_frames is reached and return id, frame, x, y."""
        while len(self.agents) and self.frame < max_frames:
            self.step()
        table = pd.DataFrame(np.vstack(self.log), columns=["frame", "id", "x", "y"])
        table[["frame", "id"]] = table[["frame", "id"]].astype(int)
        return table.sort_values(["id", "frame"], ignore_index=True)


def start_positions(trajectories: pd.DataFrame) -> pd.DataFrame:
    """First tracked position of every person. Late arrivals enter at their first frame."""
    return trajectories.sort_values("frame").groupby("id", as_index=False).first()[["id", "frame", "x", "y"]]
