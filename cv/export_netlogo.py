"""Build comparable NetLogo inputs and score approaches in corrected metres."""

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from prepare_windows import APPROACH, EXIT_X, FPS, WIDTH

SAMPLES_PER_BIN = 5
MAX_GAP = 6
JOIN_RADIUS_M = 0.35
ENTRY_BAND_M = 0.20
METHODS = ("full640", "tiles3", "hats", "petrack")


def stitch_tracks(tracks):
    """Conservatively join short, spatially close, non-overlapping ID changes."""
    tracks = tracks.sort_values(["frame", "track_id"]).drop_duplicates(["frame", "track_id"])
    starts, ends = defaultdict(list), defaultdict(list)
    for key, group in tracks.groupby("track_id", sort=False):
        head, tail = group.iloc[0], group.iloc[-1]
        starts[int(head.frame)].append((key, head.x, head.y))
        ends[int(tail.frame)].append((key, tail.x, tail.y))
    parent, consumed = {}, set()
    for frame, heads in sorted(starts.items()):
        tails = [
            row for f in range(frame - MAX_GAP, frame) for row in ends[f]
            if row[0] not in consumed
        ]
        if not tails:
            continue
        distance = np.linalg.norm(
            np.asarray([x[1:] for x in tails])[:, None, :] -
            np.asarray([x[1:] for x in heads])[None, :, :], axis=2
        )
        for tail_i, head_i in zip(*linear_sum_assignment(np.where(distance <= JOIN_RADIUS_M, distance, 1e6))):
            if distance[tail_i, head_i] > JOIN_RADIUS_M:
                continue
            tail, head = tails[tail_i][0], heads[head_i][0]
            parent[head] = parent.get(tail, tail)
            consumed.add(tail)
    return tracks.assign(track_id=tracks.track_id.map(lambda key: parent.get(key, key))), len(parent)


def inside(x, y):
    x_min, _, y_min, y_max = APPROACH
    return x_min <= x < EXIT_X and y_min <= y <= y_max and (x < 0 or abs(y) <= WIDTH / 2)


def near_entry(x, y):
    x_min, _, y_min, y_max = APPROACH
    return min(x - x_min, y - y_min, y_max - y) <= ENTRY_BAND_M


def export(tracks, start, folder):
    folder.mkdir(parents=True, exist_ok=True)
    initial, arrivals = [], []
    for key, group in tracks.groupby("track_id", sort=True):
        previous = None
        for row in group.sort_values("frame").itertuples():
            x, y, frame = row.x, row.y, row.frame
            if inside(x, y):
                if frame == start:
                    initial.append((int(key), x, y))
                    break
                crossed_entry = (previous is not None and frame - previous.frame <= MAX_GAP
                                 and not inside(previous.x, previous.y) and near_entry(x, y))
                if x < 0 and (crossed_entry or (previous is None and near_entry(x, y))):
                    arrivals.append(((frame - start) // SAMPLES_PER_BIN, int(key), x, y))
                    break
            previous = row
    arrivals.sort()
    pd.DataFrame(initial, columns=["id", "x_m", "y_m"]).to_csv(folder / "initial_occupants.csv", index=False)
    events = pd.DataFrame(arrivals, columns=["tick", "id", "x_m", "y_m"])
    events.insert(1, "t_s", events.tick * SAMPLES_PER_BIN / FPS)
    events.to_csv(folder / "arrivals.csv", index=False)
    return len(initial), len(arrivals)


def observed_exits(gt, start, target):
    events = []
    for key, group in gt.groupby("id", sort=True):
        previous = None
        for row in group.sort_values("frame").itertuples():
            if previous is not None and row.frame == previous.frame + 1 and previous.x < EXIT_X <= row.x:
                fraction = (EXIT_X - previous.x) / (row.x - previous.x)
                crossing_y = previous.y + fraction * (row.y - previous.y)
                if abs(crossing_y) <= WIDTH / 2:
                    events.append(((previous.frame + fraction - start) / FPS, key))
                    break
            previous = row
    pd.DataFrame(sorted(events), columns=["t_s", "id"]).to_csv(target, index=False)
    return len(events)
