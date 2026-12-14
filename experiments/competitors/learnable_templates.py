"""Learnable In-Context Templates (MICCAI 2026) under the shared frozen-UniverSeg protocol.

Optimizes K learnable (image, mask) support templates end-to-end through frozen UniverSeg
on the training split using Dice + BCE loss, with validation Dice checkpoint selection.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from far_icl.config import atomic_save, load_config, seed_all
from far_icl.data import load_case, load_manifest, manifest_signature
from far_icl.metrics import dice, segmentation_metrics
from far_icl.segmentation import build_segmenter

from ..result_io import save_results


class _CaseDataset(Dataset):
    def __init__(self, cases, cfg):
        self.cases = cases
        self.cfg = cfg

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, idx):
        data = load_case(self.cases[idx], self.cfg, with_mask=True)
        return data["image"], data["mask"]


def _soft_dice_bce(logits, targets):
    bce = F.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(-2, -1))
    denom = probs.sum(dim=(-2, -1)) + targets.sum(dim=(-2, -1))
    soft_dice = (2.0 * inter + 1e-6) / (denom + 1e-6)
    return 0.5 * bce + 0.5 * (1.0 - soft_dice.mean())


def _forward_logits(segmenter, images, support_images, support_masks):
    bsz = images.shape[0]
    s_img = support_images.expand(bsz, -1, -1, -1, -1)
    s_msk = support_masks.expand(bsz, -1, -1, -1, -1)
    return segmenter.model(images, s_img, s_msk)


def run(cfg, split, epochs=20, batch_size=8, lr=0.05, patience=6):
    seed_all(cfg["seed"], cfg["deterministic"])
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")
    cases = load_manifest(cfg)
    mhash = manifest_signature(cases)
    train_cases = [c for c in cases if c.split == "train"]
    val_cases = [c for c in cases if c.split == "val"]
    eval_cases = [c for c in cases if c.split == split]
    k = cfg["k"]

    segmenter = build_segmenter(cfg).to(device)
    segmenter.eval().requires_grad_(False)

    rng = np.random.default_rng(cfg["seed"])
    init_indices = rng.choice(len(train_cases), size=k, replace=False)
    init_imgs, init_msks = [], []
    for idx in init_indices:
        d = load_case(train_cases[int(idx)], cfg, with_mask=True)
        init_imgs.append(d["image"])
        init_msks.append(d["mask"])
    raw_imgs = torch.stack(init_imgs, dim=0)[None].clamp(1e-3, 1.0 - 1e-3).to(device)
    raw_msks = torch.stack(init_msks, dim=0)[None].clamp(1e-3, 1.0 - 1e-3).to(device)
    img_param = torch.nn.Parameter(torch.logit(raw_imgs))
    msk_param = torch.nn.Parameter(torch.logit(raw_msks))

    optimizer = torch.optim.AdamW([img_param, msk_param], lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    train_loader = DataLoader(_CaseDataset(train_cases, cfg), batch_size=batch_size, shuffle=True, num_workers=2)
    val_data = [load_case(c, cfg, with_mask=True) for c in val_cases]

    ckpt_path = Path(cfg["output"]) / "checkpoints" / f"learnable_templates_k{k}_seed{cfg['seed']}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    best_val, stale = -1.0, 0
    best_state = None
    train_start = time.perf_counter()

    for epoch in range(epochs):
        if stale >= patience:
            break
        losses = []
        for imgs, msks in tqdm(train_loader, desc=f"Templates K={k} {epoch + 1}/{epochs}"):
            imgs, msks = imgs.to(device), msks.to(device)
            optimizer.zero_grad(set_to_none=True)
            s_img = torch.sigmoid(img_param)
            s_msk = torch.sigmoid(msk_param)
            logits = _forward_logits(segmenter, imgs, s_img, s_msk)
            loss = _soft_dice_bce(logits, msks)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()

        with torch.no_grad():
            s_img = torch.sigmoid(img_param)
            s_msk = (torch.sigmoid(msk_param) > 0.5).float()
            val_dices = []
            for d in val_data:
                logits = _forward_logits(segmenter, d["image"][None].to(device), s_img, s_msk)
                pred = (torch.sigmoid(logits)[0] > 0.5).float()
                val_dices.append(dice(pred, d["mask"].to(device)))
            val_dice = float(np.mean(val_dices))
        print(
            {"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_dice": val_dice},
            flush=True,
        )
        if val_dice > best_val + 1e-12:
            best_val, stale = val_dice, 0
            best_state = {"img": s_img.detach().cpu(), "msk": s_msk.detach().cpu(), "val_dice": val_dice}
            atomic_save(best_state, ckpt_path)
        else:
            stale += 1

    train_seconds = time.perf_counter() - train_start
    s_img = best_state["img"].to(device)
    s_msk = best_state["msk"].to(device)

    rows = []
    with torch.no_grad():
        for case in tqdm(eval_cases, desc=f"eval_templates_k{k}/{split}"):
            data = load_case(case, cfg, with_mask=False)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            logits = _forward_logits(segmenter, data["image"][None].to(device), s_img, s_msk)
            pred = torch.sigmoid(logits)[0]
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            truth = load_case(case, cfg, with_mask=True)["mask"]
            rows.append(
                dict(
                    case_id=case.case_id,
                    patient_id=case.patient_id,
                    task=case.task,
                    domain=case.domain,
                    method="learnable_templates",
                    split=split,
                    k=k,
                    support_ids=[f"template_{i}" for i in range(k)],
                    support_patient_ids=[f"template_{i}" for i in range(k)],
                    diversity=0.0,
                    elapsed_seconds=elapsed,
                    segmentation_seconds=elapsed,
                    retrieval_seconds=0.0,
                    segmentation_calls=1,
                    support_evaluations=k,
                    peak_gpu_mb=torch.cuda.max_memory_allocated(device) / 1024**2
                    if device.type == "cuda"
                    else 0.0,
                    **segmentation_metrics(pred, truth, data["spacing"], cfg["surface_tolerance"]),
                )
            )
    note = (
        f"Learnable In-Context Templates (MICCAI 2026 adaptation): K={k} learnable 128x128 (image, mask) "
        f"templates initialized from train split, optimized via frozen UniverSeg (Dice+BCE, {epochs} max epochs, "
        f"train_seconds={train_seconds:.1f}s)."
    )
    return save_results(
        cfg,
        mhash,
        "learnable_templates",
        split,
        rows,
        extra={"adaptation_note": note, "best_val_dice": best_val, "train_seconds": train_seconds},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/isic.yaml")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=6)
    args = parser.parse_args()
    run(load_config(args.config, args.set), args.split, args.epochs, args.batch_size, args.lr, args.patience)


if __name__ == "__main__":
    main()
