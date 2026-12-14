"""Single-swap actions on a fixed-size in-context support set."""

import torch
import torch.nn.functional as F
from torch import nn

from .features import pair_features
from .retrieval import ranking_loss


def swap_actions(selected, n):
    """Return (outgoing, incoming) candidate indices in a deterministic order."""
    available = sorted(set(range(n)).difference(selected))
    return [(outgoing, incoming) for outgoing in sorted(selected) for incoming in available]


def swapped_set(selected, action):
    outgoing, incoming = action
    return tuple(sorted(incoming if item == outgoing else item for item in selected))


def transition_targets(before, after, truth, grid):
    """[region, event], normalized by all pixels in each equal-area grid cell."""
    old, new, fg = before > 0.5, after > 0.5, truth > 0.5
    became_fg, became_bg = ~old & new, old & ~new
    events = torch.cat([became_fg & fg, became_bg & ~fg, became_bg & fg, became_fg & ~fg, old == new])
    return F.adaptive_avg_pool2d(events.float(), (grid, grid)).flatten(1).T


def _cos_sim(a, b):
    return F.cosine_similarity(a, b, dim=-1, eps=1e-6)


def _swap_delta_scalars(query, features, selected, actions, feature_mode):
    """Compact scalar similarity, redundancy and shape-distance changes per action."""
    device = query["global_feature"].device
    outgoing, incoming = torch.tensor(actions, device=device, dtype=torch.long).reshape(-1, 2).T
    keys = ["global_feature"]
    if feature_mode in {"boundary", "full"}:
        keys.append("boundary")
    if feature_mode in {"failure", "full"}:
        keys.append("hard")
    scalars = []
    for key in keys:
        q = query[key][None]
        bank = torch.stack([candidate[key] for candidate in features])
        kept = (bank[sorted(selected)].sum(0) - bank[outgoing]) / max(len(selected) - 1, 1)
        sim_in = _cos_sim(q, bank[incoming])
        sim_out = _cos_sim(q, bank[outgoing])
        red_in = _cos_sim(bank[incoming], kept)
        red_out = _cos_sim(bank[outgoing], kept)
        scalars.extend([sim_in, sim_out, sim_in - sim_out, red_in, red_out, red_in - red_out])
    if feature_mode in {"shape", "full"}:
        qs = query["shape"][None]
        shapes = torch.stack([candidate["shape"] for candidate in features])
        dist_in = (qs - shapes[incoming]).norm(dim=-1)
        dist_out = (qs - shapes[outgoing]).norm(dim=-1)
        cos_in = _cos_sim(qs, shapes[incoming])
        cos_out = _cos_sim(qs, shapes[outgoing])
        scalars.extend([dist_in, dist_out, dist_out - dist_in, cos_in, cos_out, cos_in - cos_out])
    if "uncertainty" in query:
        scalars.append(query["uncertainty"].reshape(1).expand(len(actions)))
    return torch.stack(scalars, dim=-1)


def swap_inputs(query, features, state, selected, actions, feature_mode, arch="v1"):
    """Build swap inputs from the currently observed state."""
    if arch == "v3":
        device = query["global_feature"].device
        outgoing, incoming = torch.tensor(actions, device=device, dtype=torch.long).reshape(-1, 2).T
        vis_keys = ["global_feature"]
        if feature_mode in {"boundary", "full"}:
            vis_keys.append("boundary")
        if feature_mode in {"failure", "full"}:
            vis_keys.append("hard")
        q_vis = torch.stack([query[key] for key in vis_keys], dim=0)
        in_list, out_list, kept_list = [], [], []
        for key in vis_keys:
            bank = torch.stack([candidate[key] for candidate in features])
            kept = (bank[sorted(selected)].sum(0) - bank[outgoing]) / max(len(selected) - 1, 1)
            in_list.append(bank[incoming])
            out_list.append(bank[outgoing])
            kept_list.append(kept)
        if feature_mode in {"shape", "full"}:
            shapes = torch.stack([candidate["shape"] for candidate in features])
            kept_s = (shapes[sorted(selected)].sum(0) - shapes[outgoing]) / max(len(selected) - 1, 1)
            qs = query["shape"][None].expand(len(actions), -1)
            shape_feat = torch.cat(
                [qs, shapes[incoming], shapes[outgoing], kept_s, shapes[incoming] - shapes[outgoing]], dim=-1
            )
        else:
            shape_feat = torch.zeros((len(actions), 1), device=device)
        scalars = _swap_delta_scalars(query, features, selected, actions, feature_mode)
        return dict(
            q_vis=q_vis,
            in_vis=torch.stack(in_list, dim=1),
            out_vis=torch.stack(out_list, dim=1),
            kept_vis=torch.stack(kept_list, dim=1),
            shape=shape_feat,
            scalar=scalars,
            region=state,
        )
    pairs = torch.stack([pair_features(query, candidate, feature_mode) for candidate in features])
    keys = ["global_feature"]
    if feature_mode in {"shape", "full"}:
        keys.append("shape")
    if feature_mode in {"boundary", "full"}:
        keys.append("boundary")
    if feature_mode in {"failure", "full"}:
        keys.append("hard")
    supports = torch.stack([torch.cat([candidate[key] for key in keys]) for candidate in features])
    outgoing, incoming = torch.tensor(actions, device=pairs.device, dtype=torch.long).reshape(-1, 2).T
    kept = (supports[sorted(selected)].sum(0) - supports[outgoing]) / max(len(selected) - 1, 1)
    action_features = torch.cat([pairs[incoming], supports[outgoing], kept], dim=1)
    if arch == "v2":
        scalars = _swap_delta_scalars(query, features, selected, actions, feature_mode)
        return dict(action=action_features, scalar=scalars, region=state)
    return torch.cat(
        [action_features[:, None].expand(-1, len(state), -1), state[None].expand(len(actions), -1, -1)],
        dim=-1,
    )


class SwapRanker(nn.Module):
    def __init__(self, input_dim, hidden_dim=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )
        self.transition_head = nn.Linear(hidden_dim // 2, 5)
        self.gain_head = nn.Linear(hidden_dim // 2, 1)

    def forward(self, features):
        regions = self.encoder(features)
        return self.transition_head(regions), self.gain_head(regions.mean(dim=1)).squeeze(-1)


class SwapRankerV2(nn.Module):
    """Factored action/region fusion with transition-guided attention and cross-action context."""

    def __init__(self, action_dim, scalar_dim, region_dim, hidden_dim=256, dropout=0.2):
        super().__init__()
        self.region_meta_dim = min(5, region_dim)
        region_vis_dim = region_dim - self.region_meta_dim
        half = hidden_dim // 2
        self.action_proj = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.scalar_proj = nn.Sequential(
            nn.Linear(scalar_dim, half),
            nn.LayerNorm(half),
            nn.GELU(),
        )
        self.action_fuse = nn.Sequential(
            nn.Linear(hidden_dim + half, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.region_vis_proj = (
            nn.Sequential(nn.Linear(region_vis_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
            if region_vis_dim > 0
            else None
        )
        self.region_meta_proj = nn.Sequential(
            nn.Linear(self.region_meta_dim, half),
            nn.LayerNorm(half),
            nn.GELU(),
        )
        region_in = (hidden_dim if region_vis_dim > 0 else 0) + half
        self.region_fuse = nn.Sequential(
            nn.Linear(region_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, half),
            nn.LayerNorm(half),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.transition_head = nn.Linear(half, 5)
        self.region_attn = nn.Linear(half + 5, 1)
        summary_dim = half + 10 + half
        self.context_proj = nn.Sequential(
            nn.Linear(summary_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        heads = 4 if hidden_dim % 4 == 0 else 1
        self.action_attn = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.gain_head = nn.Linear(hidden_dim, 1)

    def forward(self, features):
        action_vis = self.action_proj(features["action"])
        scalar_emb = self.scalar_proj(features["scalar"])
        action_emb = self.action_fuse(torch.cat([action_vis, scalar_emb], dim=-1))
        region = features["region"]
        meta_emb = self.region_meta_proj(region[:, -self.region_meta_dim :])
        region_parts = [self.region_vis_proj(region[:, : -self.region_meta_dim]), meta_emb] if self.region_vis_proj else [meta_emb]
        region_emb = self.region_fuse(torch.cat(region_parts, dim=-1))
        a_exp = action_emb[:, None, :].expand(-1, region_emb.shape[0], -1)
        r_exp = region_emb[None, :, :].expand(action_emb.shape[0], -1, -1)
        fused = self.fusion(torch.cat([a_exp + r_exp, a_exp * r_exp], dim=-1))
        logits = self.transition_head(fused)
        probs = logits.softmax(dim=-1)
        region_trans = torch.cat([fused, probs], dim=-1)
        weights = self.region_attn(region_trans).softmax(dim=1)
        pooled = (region_trans * weights).sum(dim=1)
        summary = torch.cat([pooled, probs.mean(dim=1), scalar_emb], dim=-1)
        tokens = self.context_proj(summary)[None]
        attn_out, _ = self.action_attn(tokens, tokens, tokens, need_weights=False)
        tokens = self.attn_norm(tokens + attn_out)
        tokens = self.ffn_norm(tokens + self.ffn(tokens))
        return logits, self.gain_head(tokens[0]).squeeze(-1)


class SwapRankerV3(nn.Module):
    """Low-rank modality-shared swap encoder with risk-calibrated gain prediction."""

    def __init__(self, vis_modalities, vis_dim, shape_dim, scalar_dim, region_dim, hidden_dim=128, dropout=0.25):
        super().__init__()
        self.vis_modalities = vis_modalities
        proj_dim = max(32, hidden_dim // 2)
        self.region_meta_dim = min(5, region_dim)
        region_vis_dim = region_dim - self.region_meta_dim
        self.mod_projs = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(vis_dim, proj_dim), nn.LayerNorm(proj_dim), nn.GELU(), nn.Dropout(dropout))
                for _ in range(vis_modalities)
            ]
        )
        self.shape_proj = nn.Sequential(nn.Linear(shape_dim, proj_dim // 2), nn.LayerNorm(proj_dim // 2), nn.GELU())
        self.scalar_proj = nn.Sequential(nn.Linear(scalar_dim, proj_dim), nn.LayerNorm(proj_dim), nn.GELU())
        action_in = vis_modalities * proj_dim * 5 + (proj_dim // 2) + proj_dim
        self.action_fuse = nn.Sequential(
            nn.Linear(action_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.region_vis_proj = (
            nn.Sequential(
                nn.Linear(region_vis_dim, proj_dim), nn.LayerNorm(proj_dim), nn.GELU(), nn.Dropout(dropout)
            )
            if region_vis_dim > 0
            else None
        )
        self.region_meta_proj = nn.Sequential(
            nn.Linear(self.region_meta_dim, proj_dim // 2), nn.LayerNorm(proj_dim // 2), nn.GELU()
        )
        region_in = (proj_dim if region_vis_dim > 0 else 0) + (proj_dim // 2)
        self.region_fuse = nn.Sequential(nn.Linear(region_in, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        half = hidden_dim // 2
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, half), nn.LayerNorm(half), nn.GELU(), nn.Dropout(dropout)
        )
        self.transition_head = nn.Linear(half, 5)
        self.region_attn = nn.Linear(half + 5, 1)
        summary_dim = half + 10 + proj_dim
        self.context_proj = nn.Sequential(nn.Linear(summary_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        heads = 4 if hidden_dim % 4 == 0 else 1
        self.action_attn = nn.MultiheadAttention(hidden_dim, heads, dropout=dropout, batch_first=True)
        self.attn_norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim)
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)
        self.gain_head = nn.Linear(hidden_dim, 1)
        self.accept_head = nn.Linear(hidden_dim, 1)

    def forward(self, features):
        mod_parts = []
        for idx, proj in enumerate(self.mod_projs):
            q = proj(features["q_vis"][idx])[None]
            inc = proj(features["in_vis"][:, idx])
            out = proj(features["out_vis"][:, idx])
            kept = proj(features["kept_vis"][:, idx])
            delta = inc - out
            mod_parts.append(
                torch.cat([inc, delta, q * delta, (q - out).abs() - (q - inc).abs(), delta * kept], dim=-1)
            )
        scalar_emb = self.scalar_proj(features["scalar"])
        shape_emb = self.shape_proj(features["shape"])
        action_emb = self.action_fuse(torch.cat(mod_parts + [shape_emb, scalar_emb], dim=-1))
        region = features["region"]
        meta_emb = self.region_meta_proj(region[:, -self.region_meta_dim :])
        region_parts = (
            [self.region_vis_proj(region[:, : -self.region_meta_dim]), meta_emb]
            if self.region_vis_proj
            else [meta_emb]
        )
        region_emb = self.region_fuse(torch.cat(region_parts, dim=-1))
        a_exp = action_emb[:, None, :].expand(-1, region_emb.shape[0], -1)
        r_exp = region_emb[None, :, :].expand(action_emb.shape[0], -1, -1)
        fused = self.fusion(torch.cat([a_exp + r_exp, a_exp * r_exp], dim=-1))
        logits = self.transition_head(fused)
        probs = logits.softmax(dim=-1)
        region_trans = torch.cat([fused, probs], dim=-1)
        weights = self.region_attn(region_trans).softmax(dim=1)
        pooled = (region_trans * weights).sum(dim=1)
        summary = torch.cat([pooled, probs.mean(dim=1), scalar_emb], dim=-1)
        tokens = self.context_proj(summary)[None]
        attn_out, _ = self.action_attn(tokens, tokens, tokens, need_weights=False)
        tokens = self.attn_norm(tokens + attn_out)
        tokens = self.ffn_norm(tokens + self.ffn(tokens))
        h = tokens[0]
        raw_gain = self.gain_head(h).squeeze(-1)
        accept_logits = self.accept_head(h).squeeze(-1)
        return logits, raw_gain, accept_logits


def build_swap_model(dims, hidden_dim=256, arch="v1", dropout=0.2):
    if arch == "v3":
        return SwapRankerV3(
            dims["vis_modalities"],
            dims["vis_dim"],
            dims["shape"],
            dims["scalar"],
            dims["region"],
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
    if arch == "v2":
        return SwapRankerV2(dims["action"], dims["scalar"], dims["region"], hidden_dim, dropout)
    return SwapRanker(dims, hidden_dim)


def swap_loss(outputs, transitions, gains, transition_weight=1.0, ranking_weight=1.0):
    """Train on all actions belonging to a single query and current support set."""
    if len(outputs) == 3:
        logits, predicted, accept_logits = outputs
        loss = 5.0 * F.smooth_l1_loss(predicted, gains, beta=0.05)
        if ranking_weight:
            target_probs = F.softmax(gains / 0.05, dim=0)
            listwise = -(target_probs * F.log_softmax(predicted / 0.05, dim=0)).sum()
            pairwise = ranking_loss(predicted, gains, "pairwise", regression_weight=0.0)
            loss = loss + ranking_weight * (0.5 * listwise + 0.5 * pairwise)
        loss = loss + 0.5 * F.binary_cross_entropy_with_logits(accept_logits, (gains > 0).float())
        if transition_weight:
            loss = loss - transition_weight * (transitions * logits.log_softmax(dim=-1)).sum(dim=-1).mean()
        return loss
    logits, predicted = outputs
    loss = F.smooth_l1_loss(predicted, gains)
    if ranking_weight:
        loss = loss + ranking_weight * ranking_loss(predicted, gains, "pairwise", regression_weight=0.0)
    if transition_weight:
        loss = loss - transition_weight * (transitions * logits.log_softmax(dim=-1)).sum(dim=-1).mean()
    return loss


def swap_scores(outputs):
    """Extract calibrated selection scores from v1/v2/v3 model outputs."""
    if len(outputs) == 3:
        _, predicted, accept_logits = outputs
        return predicted * torch.sigmoid(accept_logits)
    return outputs[1]


def choose_swap(predicted_gains, threshold):
    if predicted_gains.numel() == 0:
        return None
    index = int(predicted_gains.argmax())
    return index if predicted_gains[index] > threshold else None
