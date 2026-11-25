"""w/o Regional State. Seed 42 only. Does not touch historical checkpoints.

Regional-state channels are removed from the existing swap input. The grid
axis stays, so the current gain mean-pool and 5-way transition head still
receive one vector per cell. This is not a new head. Transition NLL stays at
1, pairwise ranking stays at 1, and smooth L1 stays at 1. Grid stays 4x4.
The first linear layer therefore has a smaller input size than Full.
"""

import argparse
import json
from pathlib import Path

from far_icl.config import load_config

REPO = Path(__file__).resolve().parents[2]
NAME = "far_wo_regional_state"
TAG = "wo_regional_state_k2_n12_grid4_val_seed42"


def overrides(manifest, output, device, encoder_weights, segmenter_weights):
    values = {
        "manifest": str(Path(manifest).resolve()),
        "output": str(Path(output).resolve()),
        "device": device,
        "identity_scope": "image",
        "seed": 42,
        "k": 2,
        "initial_k": 2,
        "max_k": 2,
        "candidate_n": 12,
        "uncertainty": "none",
        "uncertainty_samples": 2,
        "epochs": 40,
        "patience": 8,
        "lr": 0.0001,
        "hidden_dim": 256,
        "correction_grid": 4,
        "swap_transition_weight": 1,
        "swap_ranking_weight": 1,
        "swap_use_regional_state": False,
        "swap_threshold": None,
        "save_predictions": False,
        "encoder": "resnet50",
        "segmenter": "universeg",
        "encoder_weights": str(Path(encoder_weights).resolve()) if encoder_weights else None,
        "segmenter_weights": str(Path(segmenter_weights).resolve()) if segmenter_weights else None,
    }
    return [f"{key}={json.dumps(value)}" for key, value in values.items()]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-base", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--encoder-weights")
    parser.add_argument("--segmenter-weights")
    args = parser.parse_args(argv)
    output = args.out_base / "ablation" / NAME
    if "same_backbone/far_icl_swap" in output.resolve().as_posix():
        raise SystemExit("refusing to write inside the historical far_icl_swap directory")
    cfg = load_config(REPO / "configs/isic.yaml", overrides(
        args.manifest, output, args.device, args.encoder_weights, args.segmenter_weights
    ))
    if cfg["swap_use_regional_state"] is not False or cfg["correction_grid"] != 4:
        raise SystemExit("w/o Regional State protocol mismatch")
    if cfg["swap_ranking_weight"] != 1 or cfg["swap_transition_weight"] != 1 or cfg["seed"] != 42:
        raise SystemExit("w/o Regional State must keep both loss terms and seed 42")
    from far_icl.pipeline import Pipeline
    from far_icl.training import train

    pipeline = Pipeline(cfg)
    pipeline.generate("swap", "train")
    pipeline.generate("swap", "val")
    checkpoint = train(pipeline, "swap", resume=True)
    pipeline.evaluate("swap", "val", checkpoint, TAG)
    print(checkpoint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
