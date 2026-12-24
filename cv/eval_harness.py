"""Compatibility entry point for the unified 0.50 m evaluator.

The old acceptance constants and legacy logging have been retired. See
evaluate_unified.py --help for the explicit complete-interval evaluation CLI.
"""
from evaluate_unified import MATCH_DISTANCE_M, detection_scores, in_box, main

if __name__ == "__main__":
    raise SystemExit(main())
