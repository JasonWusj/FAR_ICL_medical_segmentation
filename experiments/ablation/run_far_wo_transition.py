"""w/o Transition reuses the existing Dice run. It does not delete the head.

Historical VARIANT=dice sets swap_transition_weight=0. The 5-way transition
head is still constructed. Its 645 parameters receive no gradient and stay at
initialization. Regional-state channels and the pairwise ranking term stay on.
There is no historical switch that removes the module itself. This file does
not invent one.

Reuse tag: dice_k2_n12_none_val_seed42
"""

import argparse
import json
from pathlib import Path

RECORD = {
    "ablation": "wo_transition",
    "action": "reuse",
    "do_not_train": True,
    "seed": 42,
    "k": 2,
    "candidate_n": 12,
    "correction_grid": 4,
    "swap_transition_weight": 0,
    "swap_ranking_weight": 1,
    "swap_use_regional_state": True,
    "transition_head": "still_instantiated_645_parameters_not_updated",
    "effective_loss": {
        "smooth_l1_delta_dice": 1,
        "pairwise_ranking": 1,
        "ranking_internal_mse": 0,
        "transition_nll": 0,
    },
    "evidence": "loss-weight difference versus Full; not evidence that the head was removed",
    "historical_variant": "dice",
    "historical_tag": "dice_k2_n12_none_val_seed42",
    "historical_output": "$OUT_BASE/same_backbone/far_icl_swap",
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-base", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(RECORD, indent=2))
    if args.out_base:
        target = args.out_base / "ablation" / "far_wo_transition" / "REUSE.json"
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
