"""Compatibility import for PeTrack loading.

All current position, tracking and physics metrics live in evaluate_unified.py.
The former independent evaluation functions are retired: they skipped empty
frames and used a different gate. Use evaluate_trajectories with an explicit
frame interval and approach rectangle instead.
"""
from evaluate_unified import load_ground_truth, evaluate_trajectories

__all__ = ["load_ground_truth", "evaluate_trajectories"]
