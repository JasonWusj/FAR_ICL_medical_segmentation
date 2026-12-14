"""Query-grouped ranking, validation early stopping and resumable checkpoints."""

import random
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .config import atomic_save, digest, read_tensor, seed_all, write_json
from .retrieval import UtilityRanker, ranking_loss


def _to_device(x, device):
    if isinstance(x, dict):
        return {k: v.to(device) for k, v in x.items()}
    return x.to(device)


def _input_dims(x):
    if isinstance(x, dict):
        if "q_vis" in x:
            return {
                "vis_modalities": int(x["q_vis"].shape[0]),
                "vis_dim": int(x["q_vis"].shape[-1]),
                "shape": int(x["shape"].shape[-1]),
                "scalar": int(x["scalar"].shape[-1]),
                "region": int(x["region"].shape[-1]),
            }
        return {k: int(v.shape[-1]) for k, v in x.items()}
    return int(x.shape[-1])


def _swap_train_keys(cfg):
    base = ("lr", "hidden_dim", "swap_transition_weight")
    if (
        cfg["swap_arch"] == "v1"
        and cfg["swap_weight_decay"] == 0.01
        and cfg["swap_lr_schedule"] == "none"
        and cfg["swap_select_metric"] == "loss"
    ):
        return base
    return base + ("swap_arch", "swap_dropout", "swap_weight_decay", "swap_lr_schedule", "swap_select_metric")


def _groups(path, pipeline, kind, lookup):
    sample = read_tensor(path)
    if kind not in {"correction", "swap"}:
        return sample["groups"]

    candidates = [lookup[case_id] for case_id in sample["candidate_ids"]]
    if kind == "swap":
        from .swap import swap_inputs

        inputs = swap_inputs(
            sample["query"],
            candidates,
            sample["regional_state"],
            sample["selected"],
            sample["actions"],
            pipeline.cfg["feature_mode"],
            arch=pipeline.cfg["swap_arch"],
        )
        return [{"x": inputs, "y": sample["deltas"].float(), "transitions": sample["transitions"]}]
    from .correction import correction_inputs

    inputs = correction_inputs(
        sample["query"], candidates, sample["regional_state"], pipeline.cfg["feature_mode"]
    )
    if inputs.shape[:2] != sample["targets"].shape[:2]:
        raise ValueError(f"Correction feature/label mismatch: {path}")
    return [{"x": inputs, "y": sample["targets"]}]


def _loss_and_scores(model, group, cfg, kind):
    outputs = model(_to_device(group["x"], cfg["device"]))
    y = group["y"].to(cfg["device"])
    if kind == "swap":
        from .swap import swap_loss, swap_scores

        return (
            swap_loss(outputs, group["transitions"].to(y.device), y, cfg["swap_transition_weight"]),
            swap_scores(outputs),
            y,
        )
    if kind == "correction":
        from .correction import correction_loss

        loss = correction_loss(
            outputs, y, cfg["loss"], cfg["regression_weight"], cfg["correction_harm_weight"]
        )
        return (
            loss,
            (outputs[..., 0] - cfg["correction_harm_weight"] * outputs[..., 1]).mean(1),
            (y[..., 0] - cfg["correction_harm_weight"] * y[..., 1]).mean(1),
        )
    return ranking_loss(outputs, y, cfg["loss"], cfg["regression_weight"]), outputs, y


def checkpoint_path(pipeline, kind):
    keys = ("loss", "lr", "hidden_dim", "regression_weight")
    if kind == "correction":
        keys += ("correction_harm_weight",)
    if kind == "swap":
        keys = _swap_train_keys(pipeline.cfg)
    train_id = digest({k: pipeline.cfg[k] for k in keys})[:12]
    return (
        Path(pipeline.cfg["output"])
        / "checkpoints"
        / pipeline.signature_for(kind)[:20]
        / kind
        / train_id
        / "best.pt"
    )


def train(pipeline, kind, resume=False):
    cfg, device = pipeline.cfg, pipeline.device
    seed_all(cfg["seed"], cfg["deterministic"])
    paths = {split: sorted((pipeline.artifact_dir(kind) / split).glob("*.pt")) for split in ("train", "val")}
    if not all(paths.values()):
        raise ValueError("Generate both train and val supervision before training")
    patients = {}
    for split, files in paths.items():
        patients[split] = set()
        expected_ids = {c.case_id for c in pipeline.queries(split)}
        actual_ids = set()
        for path in files:
            sample = read_tensor(path)
            if (
                sample["signature"] != pipeline.signature_for(kind)
                or sample["split"] != split
                or sample["kind"] != kind
            ):
                raise ValueError(f"Invalid supervision provenance: {path}")
            actual_ids.add(sample["case_id"])
            patients[split].add(sample["patient_id"])
        if expected_ids != actual_ids:
            raise ValueError(f"Incomplete {split} supervision; rerun generate")
    if patients["train"] & patients["val"]:
        raise ValueError("Patient leakage in ranker supervision")
    lookup = {entry["case"]["case_id"]: entry["features"] for entry in pipeline.bank.entries}
    input_dim = _input_dims(_groups(paths["train"][0], pipeline, kind, lookup)[0]["x"])
    if kind == "swap":
        from .swap import build_swap_model

        model = build_swap_model(
            input_dim, cfg["hidden_dim"], arch=cfg["swap_arch"], dropout=cfg["swap_dropout"]
        ).to(device)
    elif kind == "correction":
        from .correction import CorrectionRanker

        model = CorrectionRanker(input_dim, cfg["hidden_dim"]).to(device)
    else:
        model = UtilityRanker(input_dim, cfg["hidden_dim"]).to(device)
    weight_decay = cfg["swap_weight_decay"] if kind == "swap" else 0.01
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=cfg["lr"] * 0.05)
        if kind == "swap" and cfg["swap_lr_schedule"] == "cosine"
        else None
    )
    best_path = checkpoint_path(pipeline, kind)
    last_path = best_path.with_name("last.pt")
    first_epoch, best_loss, best_gain, stale, history = 0, float("inf"), -float("inf"), 0, []
    if resume and last_path.exists():
        state = read_tensor(last_path)
        if state["signature"] != pipeline.signature_for(kind) or state["kind"] != kind:
            raise ValueError("Resume provenance mismatch")
        keys = ("hidden_dim", "lr", "loss", "regression_weight")
        if kind == "correction":
            keys += ("correction_harm_weight",)
        if kind == "swap":
            keys = _swap_train_keys(cfg)
        for key in keys:
            if state["config"].get(key) != cfg[key]:
                raise ValueError(f"Resume config mismatch: {key}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None and "scheduler" in state:
            scheduler.load_state_dict(state["scheduler"])
        first_epoch, best_loss, best_gain, stale, history = (
            state["epoch"] + 1,
            state["best_loss"],
            state.get("best_gain", -float("inf")),
            state["stale"],
            state["history"],
        )
    for epoch in range(first_epoch, cfg["epochs"]):
        if stale >= cfg["patience"]:
            break
        order = list(paths["train"])
        random.Random(cfg["seed"] + epoch).shuffle(order)
        model.train()
        losses = []
        for path in tqdm(order, desc=f"Train {kind} {epoch + 1}/{cfg['epochs']}"):
            groups = _groups(path, pipeline, kind, lookup)
            # One update per query: long marginal trajectories do not overweight a patient slice.
            optimizer.zero_grad(set_to_none=True)
            query_loss = 0.0
            for group in groups:
                loss, _, _ = _loss_and_scores(model, group, cfg, kind)
                loss = loss / len(groups)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss: {path}")
                loss.backward()
                query_loss += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(query_loss)
        model.eval()
        validation, regrets = [], []
        swap_choices = []
        with torch.no_grad():
            for path in paths["val"]:
                group_losses, group_regrets = [], []
                for group in _groups(path, pipeline, kind, lookup):
                    loss, scores, utilities = _loss_and_scores(model, group, cfg, kind)
                    group_losses.append(float(loss))
                    group_regrets.append(float(utilities.max() - utilities[scores.argmax()]))
                    if kind == "swap":
                        swap_choices.append(
                            (float(scores.max()), float(utilities[scores.argmax()]), float(utilities.max()))
                        )
                validation.append(float(np.mean(group_losses)))
                regrets.append(float(np.mean(group_regrets)))
        val = float(np.mean(validation))
        if not np.isfinite(val):
            raise FloatingPointError("Nonfinite validation loss")
        if scheduler is not None:
            scheduler.step()
        log = dict(
            epoch=epoch + 1,
            train_loss=float(np.mean(losses)),
            val_loss=val,
            val_selection_regret=float(np.mean(regrets)),
        )
        if kind == "swap":
            if cfg["swap_arch"] == "v3":
                preds = np.array([predicted for predicted, _, _ in swap_choices], dtype=np.float64)
                grid = [round(0.002 * i, 4) for i in range(41)]
                quantiles = [round(float(q), 5) for q in np.quantile(preds, np.linspace(0.05, 0.8, 16))]
                thresholds = tuple(sorted(set(grid + quantiles)))
            elif cfg["swap_arch"] == "v2":
                thresholds = tuple(round(0.0025 * i, 4) for i in range(13))
            else:
                thresholds = (0.0, 0.005, 0.01, 0.02)
            # Each validation query contributes its best predicted action or a no-op.
            gain, threshold = max(
                (
                    sum(actual if predicted > t else 0 for predicted, actual, _ in swap_choices)
                    / len(swap_choices),
                    t,
                )
                for t in thresholds
            )
            log.update(
                swap_threshold=threshold,
                val_selected_delta_dice=gain,
                val_selection_regret=float(np.mean([max(0.0, best) for _, _, best in swap_choices])) - gain,
            )
            if cfg["swap_select_metric"] == "gain":
                improved = (gain > best_gain + 1e-12) or (abs(gain - best_gain) <= 1e-12 and val < best_loss)
                if improved:
                    best_gain, best_loss, stale = gain, min(best_loss, val), 0
                else:
                    stale += 1
            else:
                improved = val < best_loss
                best_loss, stale = (val, 0) if improved else (best_loss, stale + 1)
        else:
            improved = val < best_loss
            best_loss, stale = (val, 0) if improved else (best_loss, stale + 1)
        history.append(log)
        print(log, flush=True)
        state = dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            epoch=epoch,
            input_dim=input_dim,
            hidden_dim=cfg["hidden_dim"],
            kind=kind,
            signature=pipeline.signature_for(kind),
            best_loss=best_loss,
            best_gain=best_gain,
            stale=stale,
            history=history,
            config=cfg,
        )
        if scheduler is not None:
            state["scheduler"] = scheduler.state_dict()
        if kind == "swap":
            state["swap_threshold"] = log["swap_threshold"]
        if improved:
            atomic_save(state, best_path)
        atomic_save(state, last_path)
        write_json(history, best_path.with_name("history.json"))
    if not best_path.exists():
        raise RuntimeError("No valid best checkpoint produced")
    return best_path
