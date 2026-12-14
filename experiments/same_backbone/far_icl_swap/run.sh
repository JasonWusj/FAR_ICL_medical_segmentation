#!/usr/bin/env bash
set -Eeuo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/../../common.sh"

OUT="$OUT_BASE/same_backbone/far_icl_swap"
SPLIT="${SPLIT:-val}"
VARIANT="${VARIANT:-full}"
UNCERTAINTY="${UNCERTAINTY:-none}"
ENCODER="${ENCODER:-resnet50}"
SWAP_INIT_METHOD="${SWAP_INIT_METHOD:-knn}"
setting_tag="k${K}_n${CANDIDATE_N}_${UNCERTAINTY}"
if [[ "$ENCODER" != "resnet50" ]]; then setting_tag+="_${ENCODER}"; fi
if [[ "$SWAP_INIT_METHOD" != "knn" ]]; then setting_tag+="_init_${SWAP_INIT_METHOD}"; fi
if [[ -n "${SWAP_THRESHOLD:-}" ]]; then setting_tag+="_t${SWAP_THRESHOLD}"; fi
mkdir -p "$OUT/logs"
args=(--config configs/isic.yaml "${common_args[@]}" --set "initial_k=$K"
      --set "encoder=$ENCODER" --set "swap_init_method=$SWAP_INIT_METHOD"
      --set "output=$OUT" --set "uncertainty=$UNCERTAINTY" --set "epochs=${EPOCHS:-40}"
      --set "patience=${PATIENCE:-8}" --set "lr=${LR:-0.0001}")
run_variant() {
  local command="$1" variant="$2" split="$3"
  local method="$variant" weight=1
  local extra_args=()
  case "$variant" in
    full) method=swap ;;
    dice) method=swap; weight=0 ;;
    v2)
      method=swap
      extra_args=(
        --set swap_arch=v2
        --set "swap_dropout=${SWAP_DROPOUT:-0.25}"
        --set "swap_weight_decay=${SWAP_WEIGHT_DECAY:-0.02}"
        --set "swap_lr_schedule=${SWAP_LR_SCHEDULE:-cosine}"
        --set "swap_select_metric=${SWAP_SELECT_METRIC:-gain}"
      )
      ;;
    v3)
      method=swap
      extra_args=(
        --set swap_arch=v3
        --set "hidden_dim=${HIDDEN_DIM:-128}"
        --set "lr=${LR:-0.0003}"
        --set "swap_dropout=${SWAP_DROPOUT:-0.3}"
        --set "swap_weight_decay=${SWAP_WEIGHT_DECAY:-0.03}"
        --set "swap_lr_schedule=${SWAP_LR_SCHEDULE:-cosine}"
        --set "swap_select_metric=${SWAP_SELECT_METRIC:-gain}"
      )
      ;;
    knn|repair_cover) ;;
    *) echo "Unknown VARIANT: $variant" >&2; return 2 ;;
  esac
  local tag="${variant}_${setting_tag}_${split}_seed${SEED}"
  "$PYTHON" -m far_icl.cli "$command" --method "$method" --split "$split" --tag "$tag" --resume \
    "${args[@]}" "${extra_args[@]}" --set "swap_transition_weight=$weight" \
    --set "swap_threshold=${SWAP_THRESHOLD:-null}" 2>&1 | tee "$OUT/logs/$tag.log"
}
case "${1:-train}" in
  oracle)
    "$PYTHON" -m far_icl.cli swap-oracle --split val "${args[@]}" 2>&1 | tee "$OUT/logs/oracle.log"
    ;;
  train) run_variant run "$VARIANT" val ;;
  eval) run_variant evaluate "$VARIANT" "$SPLIT" ;;
  suite)
    for variant in knn repair_cover dice full; do run_variant run "$variant" val; done
    suffix="_${setting_tag}_val_seed${SEED}"
    for variant in knn repair_cover dice; do
      "$PYTHON" scripts/compare_results.py "$OUT/results/$variant$suffix/per_case.json" \
        "$OUT/results/full$suffix/per_case.json" --seed "$SEED" | tee "$OUT/logs/full_vs_$variant$suffix.json"
    done
    ;;
  compare_v2)
    for variant in knn full v2; do run_variant run "$variant" val; done
    suffix="_${setting_tag}_val_seed${SEED}"
    for variant in knn full; do
      "$PYTHON" scripts/compare_results.py "$OUT/results/$variant$suffix/per_case.json" \
        "$OUT/results/v2$suffix/per_case.json" --seed "$SEED" | tee "$OUT/logs/v2_vs_$variant$suffix.json"
    done
    ;;
  compare_v3)
    for variant in knn full v2 v3; do run_variant run "$variant" val; done
    suffix="_${setting_tag}_val_seed${SEED}"
    for variant in knn full v2; do
      "$PYTHON" scripts/compare_results.py "$OUT/results/$variant$suffix/per_case.json" \
        "$OUT/results/v3$suffix/per_case.json" --seed "$SEED" | tee "$OUT/logs/v3_vs_$variant$suffix.json"
    done
    ;;
  *) echo "Usage: bash run.sh [oracle|train|eval|suite|compare_v2|compare_v3]" >&2; exit 2 ;;
esac
