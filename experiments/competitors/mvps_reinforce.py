"""MVPS-style policy-gradient selector (MICCAI 2024 adaptation) under frozen UniverSeg.

Selects K support cases directly from the Top-N candidate pool using REINFORCE with a moving
baseline and segmentation Dice reward — without initial segmentation, regional transition heads,
or swap abstention — isolating the value of failure-aware counterfactual refinement.
"""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm

from far_icl.config import atomic_save, load_config, seed_all
from far_icl.data import load_case
from far_icl.metrics import dice, diversity, segmentation_metrics
from far_icl.pipeline import Pipeline

from ..result_io import save_results


class MVPSPolicy(nn.Module):
    def __init__(self, feat_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, query_feat, cand_feats):
        q = query_feat[None].expand_as(cand_feats)
        x = torch.cat([q, cand_feats, (q - cand_feats).abs(), q * cand_feats], dim=-1)
        return self.net(x).squeeze(-1)


def _sample_without_replacement(logits, k):
    remaining = list(range(logits.numel()))
    chosen, log_probs = [], []
    for _ in range(k):
        sub_logits = logits[remaining]
        dist = torch.distributions.Categorical(logits=sub_logits)
        pick = int(dist.sample())
        log_probs.append(dist.log_prob(torch.tensor(pick, device=logits.device)))
        chosen.append(remaining.pop(pick))
    return chosen, torch.stack(log_probs).sum()


def run(cfg, split, epochs=15, lr=1e-4, train_steps_per_epoch=512, patience=5):
    seed_all(cfg["seed"], cfg["deterministic"])
    pipe = Pipeline(cfg)
    device = pipe.device
    k = cfg["k"]

    train_cases = pipe.queries("train")
    val_cases = pipe.queries("val")
    eval_cases = pipe.queries(split)

    # Precompute bank features lookup for fast policy updates.
    bank_by_id = {entry["case"]["case_id"]: entry for entry in pipe.bank.entries}
    feat_dim = pipe.bank.entries[0]["features"]["global_feature"].numel()
    policy = MVPSPolicy(feat_dim, cfg["hidden_dim"]).to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.01)

    # Cache val query data & candidates once to make validation fast.
    val_cache = []
    for case in tqdm(val_cases, desc="MVPS cache val"):
        data = load_case(case, cfg, with_mask=True)
        z, _ = pipe.encoder(data["rgb"][None].to(device))
        cands = pipe.bank.candidates(case, z[0], cfg["candidate_n"])
        cand_feats = torch.stack([c["features"]["global_feature"] for c in cands]).to(device)
        val_cache.append((data["image"], data["mask"], z[0], cands, cand_feats))

    ckpt_path = Path(cfg["output"]) / "checkpoints" / f"mvps_reinforce_k{k}_n{cfg['candidate_n']}_seed{cfg['seed']}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    best_val, stale, baseline = -1.0, 0, 0.70
    best_state = None
    train_start = time.perf_counter()

    for epoch in range(epochs):
        if stale >= patience:
            break
        policy.train()
        order = list(train_cases)
        random.Random(cfg["seed"] + epoch).shuffle(order)
        order = order[: min(train_steps_per_epoch, len(order))]
        rewards = []
        for case in tqdm(order, desc=f"MVPS K={k} {epoch + 1}/{epochs}"):
            entry = bank_by_id[case.case_id]
            q_feat = entry["features"]["global_feature"].to(device)
            cands = pipe.bank.candidates(case, q_feat, cfg["candidate_n"])
            cand_feats = torch.stack([c["features"]["global_feature"] for c in cands]).to(device)
            logits = policy(q_feat, cand_feats)
            chosen, log_prob = _sample_without_replacement(logits, k)
            with torch.no_grad():
                pred = pipe.segmenter(entry["image"], [cands[j] for j in chosen])
                reward = float(dice(pred.cpu(), entry["mask"]))
            advantage = reward - baseline
            baseline = 0.95 * baseline + 0.05 * reward
            optimizer.zero_grad(set_to_none=True)
            loss = -advantage * log_prob
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
            optimizer.step()
            rewards.append(reward)

        policy.eval()
        val_dices = []
        with torch.no_grad():
            for img, mask, q_feat, cands, cand_feats in val_cache:
                logits = policy(q_feat, cand_feats)
                chosen = torch.topk(logits, k).indices.tolist()
                pred = pipe.segmenter(img, [cands[j] for j in chosen])
                val_dices.append(float(dice(pred.cpu(), mask)))
        val_dice = float(np.mean(val_dices))
        print(
            {"epoch": epoch + 1, "train_reward": float(np.mean(rewards)), "val_dice": val_dice},
            flush=True,
        )
        if val_dice > best_val + 1e-12:
            best_val, stale = val_dice, 0
            best_state = {key: val.detach().cpu() for key, val in policy.state_dict().items()}
            atomic_save({"model": best_state, "val_dice": val_dice, "config": cfg}, ckpt_path)
        else:
            stale += 1

    train_seconds = time.perf_counter() - train_start
    policy.load_state_dict({key: val.to(device) for key, val in best_state.items()})
    policy.eval()

    rows = []
    with torch.no_grad():
        for case in tqdm(eval_cases, desc=f"eval_mvps_k{k}/{split}"):
            pipe.segmenter.reset_stats()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            pipe.segmenter.sync()
            t0 = time.perf_counter()
            data = load_case(case, cfg, with_mask=False)
            z, _ = pipe.encoder(data["rgb"][None].to(device))
            cands = pipe.bank.candidates(case, z[0], cfg["candidate_n"])
            cand_feats = torch.stack([c["features"]["global_feature"] for c in cands]).to(device)
            logits = policy(z[0], cand_feats)
            chosen = torch.topk(logits, k).indices.tolist()
            supports = [cands[j] for j in chosen]
            pred = pipe.segmenter(data["image"], supports)
            pipe.segmenter.sync()
            elapsed = time.perf_counter() - t0
            truth = load_case(case, cfg, with_mask=True)["mask"]
            selected_feats = [s["features"]["global_feature"] for s in supports]
            rows.append(
                dict(
                    case_id=case.case_id,
                    patient_id=case.patient_id,
                    task=case.task,
                    domain=case.domain,
                    method="mvps_reinforce",
                    split=split,
                    k=len(supports),
                    support_ids=[s["case"]["case_id"] for s in supports],
                    support_patient_ids=[s["case"]["patient_id"] for s in supports],
                    diversity=diversity(torch.stack(selected_feats)),
                    elapsed_seconds=elapsed,
                    segmentation_seconds=pipe.segmenter.seconds,
                    retrieval_seconds=max(0.0, elapsed - pipe.segmenter.seconds),
                    segmentation_calls=pipe.segmenter.calls,
                    support_evaluations=pipe.segmenter.support_evaluations,
                    peak_gpu_mb=torch.cuda.max_memory_allocated(device) / 1024**2
                    if device.type == "cuda"
                    else 0.0,
                    **segmentation_metrics(pred, truth, data["spacing"], cfg["surface_tolerance"]),
                )
            )
    note = (
        f"MVPS policy-gradient selector (MICCAI 2024 adaptation): REINFORCE with moving baseline and "
        f"frozen UniverSeg Dice reward on Top-{cfg['candidate_n']} pool, K={k}, no initial pass or abstention "
        f"(train_seconds={train_seconds:.1f}s)."
    )
    return save_results(
        cfg,
        pipe.manifest_hash,
        "mvps_reinforce",
        split,
        rows,
        extra={"adaptation_note": note, "best_val_dice": best_val, "train_seconds": train_seconds},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/isic.yaml")
    parser.add_argument("--set", action="append", default=[])
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--train-steps", type=int, default=512)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()
    run(load_config(args.config, args.set), args.split, args.epochs, args.lr, args.train_steps, args.patience)


if __name__ == "__main__":
    main()
