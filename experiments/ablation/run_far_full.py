"""Full FAR-ICL is the existing seed-42 protocol. Do not train it again.

Effective loss, from far_icl/swap.py and far_icl/training.py, not from the name:
smooth L1 on Delta Dice weight 1; pairwise ranking weight 1; the ranking
function's own MSE is hard-coded at 0; transition soft-label NLL weight 1.
Regional-state channels are on. Grid is 4x4. The transition head is present.

Historical result tag: full_k2_n12_none_val_seed42
Historical directory: $OUT_BASE/same_backbone/far_icl_swap
"""

import argparse
import json
from pathlib import Path

RECORD = {
    "ablation": "full",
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
    "historical_script": "experiments/same_backbone/far_icl_swap/run.sh",
    "historical_variant": "full",
    "historical_tag": "full_k2_n12_none_val_seed42",
    "historical_output": "$OUT_BASE/same_backbone/far_icl_swap",
    "identical_to": "grid4",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-base", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(RECORD, indent=2))
    if args.out_base:
        target = args.out_base / "ablation" / "far_full" / "REUSE.json"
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
