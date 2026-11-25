"""Grid 4x4 is the existing Full protocol. Do not train a second copy.

correction_grid=4 is the historical default. Supervision, loss weights, K=2,
and Top-12 are unchanged. Reuse full_k2_n12_none_val_seed42.
"""

import argparse
import json
from pathlib import Path

RECORD = {
    "ablation": "grid4",
    "action": "reuse",
    "do_not_train": True,
    "seed": 42,
    "k": 2,
    "candidate_n": 12,
    "correction_grid": 4,
    "swap_transition_weight": 1,
    "swap_ranking_weight": 1,
    "swap_use_regional_state": True,
    "effective_loss": {
        "smooth_l1_delta_dice": 1,
        "pairwise_ranking": 1,
        "ranking_internal_mse": 0,
        "transition_nll": 1,
    },
    "historical_tag": "full_k2_n12_none_val_seed42",
    "historical_output": "$OUT_BASE/same_backbone/far_icl_swap",
    "identical_to": "full",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-base", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(RECORD, indent=2))
    if args.out_base:
        target = args.out_base / "ablation" / "far_grid4" / "REUSE.json"
        if "same_backbone/far_icl_swap" in target.resolve().as_posix():
            raise SystemExit("refusing to write inside the historical far_icl_swap directory")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise SystemExit(f"refusing to overwrite {target}")
        target.write_text(json.dumps(RECORD, indent=2) + "\n")
        print(target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
