from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .db import ARTIFACT_DIR


def _import_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        return torch, nn, F
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("PyTorch is required for training and rollout. Run `pnpm setup`.") from exc


def choose_device(requested: str = "auto") -> str:
    torch, _, _ = _import_torch()
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def numeric_value(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, list) and value:
        return float(value[0])
    if isinstance(value, str):
        return (sum(ord(c) for c in value) % 1000) / 1000.0
    return 0.0


def frames_to_canvas(artifact: dict[str, Any], examples: list[dict[str, Any]], device: str):
    torch, _, _ = _import_torch()
    fields = artifact["field_registry"]
    field_index = {f["path"]: f for f in fields}
    t_steps = artifact["time_steps"]
    d_model = artifact["d_model"]
    n_positions = max(int(artifact["num_positions"]), 1)
    spatial_volume = max(1, n_positions // max(1, t_steps))
    samples = []
    masks = []
    if not examples:
        raise ValueError("Training requires at least one sparse dynamics example")
    for ex in examples:
        x = torch.zeros(n_positions, d_model, device=device)
        m = torch.zeros(n_positions, device=device)
        for frame in ex.get("observed_frames", []):
            t = min(max(int(frame.get("t", 0)), 0), t_steps - 1)
            for val in frame.get("values", []):
                meta = field_index.get(val.get("field_path"))
                if meta is None:
                    continue
                scalar = numeric_value(val.get("value"))
                for idx in meta.get("indices", []):
                    if 0 <= idx < n_positions and idx // spatial_volume == t:
                        x[idx, :] = scalar
                        m[idx] = 1.0
        if m.sum().item() <= 0:
            raise ValueError(f"Example {ex.get('id', '<unknown>')} has no values bound to compiled fields")
        samples.append(x)
        masks.append(m)
    return torch.stack(samples), torch.stack(masks)


def build_model(n_positions: int, d_model: int):
    torch, nn, _ = _import_torch()

    class TinyCanvasDenoiser(nn.Module):
        def __init__(self):
            super().__init__()
            self.time = nn.Sequential(nn.Linear(1, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
            enc = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=max(1, min(4, d_model // 8)),
                dim_feedforward=d_model * 4,
                dropout=0.05,
                batch_first=True,
                activation="gelu",
            )
            self.net = nn.TransformerEncoder(enc, num_layers=2)
            self.out = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model))

        def forward(self, x, t):
            emb = self.time(t.float().view(-1, 1) / 1000.0).unsqueeze(1)
            return self.out(self.net(x + emb))

    return TinyCanvasDenoiser()


def train_diffusion(
    *,
    job_id: str,
    artifact: dict[str, Any],
    examples: list[dict[str, Any]],
    epochs: int,
    learning_rate: float,
    diffusion_steps: int,
    device: str,
    emit,
) -> dict[str, Any]:
    torch, _, F = _import_torch()
    device = choose_device(device)
    x_clean, presence = frames_to_canvas(artifact, examples, device)
    n_positions = x_clean.shape[1]
    d_model = x_clean.shape[2]
    model = build_model(n_positions, d_model).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    alphas = torch.linspace(0.999, 0.02, diffusion_steps, device=device).cumprod(0)
    output_mask = presence.clamp(0, 1)
    if output_mask.sum() == 0:
        output_mask[:] = 1.0

    losses: list[float] = []
    for epoch in range(epochs):
        model.train()
        t = torch.randint(0, diffusion_steps, (x_clean.shape[0],), device=device)
        noise = torch.randn_like(x_clean)
        a = alphas[t].view(-1, 1, 1)
        x_noisy = a.sqrt() * x_clean + (1 - a).sqrt() * noise
        pred = model(x_noisy, t)
        per_pos = F.mse_loss(pred, noise, reduction="none").mean(-1)
        loss = (per_pos * output_mask).sum() / output_mask.sum().clamp_min(1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach().cpu()))
        emit({"kind": "metric", "epoch": epoch + 1, "epochs": epochs, "loss": losses[-1], "device": device})

    ckpt_dir = ARTIFACT_DIR / "checkpoints" / job_id
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / "model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "artifact": artifact,
            "d_model": d_model,
            "n_positions": n_positions,
            "diffusion_steps": diffusion_steps,
            "losses": losses,
        },
        path,
    )
    return {"checkpoint_path": str(path), "loss": losses[-1] if losses else None, "device": device, "losses": losses}


def load_checkpoint(checkpoint_path: str, device: str):
    torch, _, _ = _import_torch()
    device = choose_device(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model = build_model(ckpt["n_positions"], ckpt["d_model"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt, device


def rollout(
    *,
    artifact: dict[str, Any],
    checkpoint_path: str | None,
    source_frames: list[dict[str, Any]],
    horizon: int,
    sample_count: int,
    top_k: int,
    device: str = "auto",
) -> dict[str, Any]:
    torch, _, _ = _import_torch()
    device = choose_device(device)
    fields = [f for f in artifact["field_registry"] if f.get("kind") != "coarse"]
    field_paths = [f["path"] for f in fields]
    t_steps = min(horizon, artifact["time_steps"])
    examples = [{"observed_frames": source_frames}]
    cond, mask = frames_to_canvas(artifact | {"time_steps": t_steps}, examples, device)
    cond = cond[0]
    mask = mask[0].unsqueeze(-1)

    if checkpoint_path:
        model, ckpt, device = load_checkpoint(checkpoint_path, device)
        diffusion_steps = int(ckpt.get("diffusion_steps", 40))
    else:
        model = build_model(cond.shape[0], artifact["d_model"]).to(device).eval()
        diffusion_steps = 40

    alphas = torch.linspace(0.999, 0.02, diffusion_steps, device=device).cumprod(0)
    samples = []
    with torch.no_grad():
        for _ in range(sample_count):
            x = torch.randn_like(cond)
            x = x * (1 - mask) + cond * mask
            for step in reversed(range(diffusion_steps)):
                t = torch.tensor([step], device=device)
                pred_noise = model(x.unsqueeze(0), t).squeeze(0)
                a = alphas[step]
                a_prev = alphas[step - 1] if step > 0 else torch.tensor(1.0, device=device)
                x0 = (x - (1 - a).sqrt() * pred_noise) / a.sqrt().clamp_min(1e-6)
                noise = torch.randn_like(x) if step > 0 else torch.zeros_like(x)
                x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * noise
                x = x * (1 - mask) + cond * mask
            samples.append(x.detach().cpu().numpy())

    decoded = [_decode_sample(s, t_steps, fields, artifact["d_model"]) for s in samples]
    branches = _cluster_rollouts(decoded, top_k)
    tendencies = _tendencies(decoded, field_paths)
    gradients = _entity_gradients(decoded, fields)
    return {
        "frames": decoded[0] if decoded else [],
        "branches": branches,
        "tendencies": tendencies,
        "gradients": gradients,
        "stats": {
            "sample_count": sample_count,
            "field_count": len(field_paths),
            "device": device,
        },
    }


def _decode_sample(sample: np.ndarray, t_steps: int, fields: list[dict[str, Any]], d_model: int) -> list[dict[str, Any]]:
    frames = []
    spatial_volume = max(1, sample.shape[0] // max(1, t_steps))
    for t in range(t_steps):
        values = []
        for meta in fields:
            idxs = [i for i in meta.get("indices", []) if 0 <= i < sample.shape[0] and i // spatial_volume == t]
            if not idxs:
                continue
            values.append({"field_path": meta["path"], "value": float(sample[idxs].mean()), "confidence": 0.6})
        frames.append({"t": t, "values": values})
    return frames


def _cluster_rollouts(decoded: list[list[dict[str, Any]]], top_k: int) -> list[dict[str, Any]]:
    """k-means cluster rollouts on their terminal field-value vectors.

    Uses a deterministic furthest-first init + Lloyd iterations on terminal
    state. Each cluster reports probability mass, score (mean cluster norm),
    and the medoid sample as its representative trajectory.
    """
    if not decoded:
        return []
    paths: list[str] = sorted({v["field_path"] for f in decoded for v in (f[-1]["values"] if f else [])})
    if not paths:
        return []
    terminal_vecs = np.zeros((len(decoded), len(paths)), dtype=float)
    for i, frames in enumerate(decoded):
        if not frames:
            continue
        m = {v["field_path"]: float(v["value"]) for v in frames[-1]["values"]}
        terminal_vecs[i] = [m.get(p, 0.0) for p in paths]
    k = max(1, min(top_k, len(decoded)))

    # furthest-first initialization for stability
    rng = np.random.default_rng(seed=0)
    centers = [int(rng.integers(0, len(decoded)))]
    while len(centers) < k:
        d = np.min(np.linalg.norm(terminal_vecs[:, None, :] - terminal_vecs[centers, :], axis=-1), axis=1)
        centers.append(int(np.argmax(d)))
    centroids = terminal_vecs[centers].copy()

    for _ in range(8):
        dists = np.linalg.norm(terminal_vecs[:, None, :] - centroids[None, :, :], axis=-1)
        assign = np.argmin(dists, axis=1)
        new_centroids = np.stack([
            terminal_vecs[assign == c].mean(axis=0) if np.any(assign == c) else centroids[c]
            for c in range(k)
        ])
        if np.allclose(new_centroids, centroids, atol=1e-6):
            break
        centroids = new_centroids

    branches: list[dict[str, Any]] = []
    for c in range(k):
        members = np.where(assign == c)[0]
        if members.size == 0:
            continue
        member_vecs = terminal_vecs[members]
        within = np.linalg.norm(member_vecs - centroids[c], axis=1)
        medoid = int(members[int(np.argmin(within))])
        branches.append({
            "id": f"branch_{c+1}",
            "label": f"Rollout cluster {c+1}",
            "probability": float(members.size / len(decoded)),
            "sample_ids": members.tolist(),
            "representative_frames": decoded[medoid],
            "score": float(np.linalg.norm(centroids[c])),
        })
    branches.sort(key=lambda b: b["probability"], reverse=True)
    return branches


def _tendencies(decoded: list[list[dict[str, Any]]], field_paths: list[str]) -> list[dict[str, Any]]:
    if not decoded or len(decoded[0]) < 2:
        return []
    out = []
    for path in field_paths:
        vals = []
        for frames in decoded:
            a = next((v["value"] for v in frames[0]["values"] if v["field_path"] == path), 0)
            b = next((v["value"] for v in frames[min(1, len(frames)-1)]["values"] if v["field_path"] == path), 0)
            vals.append(b - a)
        out.append({"field_path": path, "drift": float(np.mean(vals)), "uncertainty": float(np.std(vals))})
    return sorted(out, key=lambda x: abs(x["drift"]), reverse=True)[:24]


def _entity_gradients(decoded: list[list[dict[str, Any]]], fields: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cross-sample correlation between source-entity initial state and
    target-entity terminal state, used as a finite-sample sensitivity proxy.
    Sign comes from the correlation; strength is its absolute value.
    """
    entities = sorted({f["entity_id"] for f in fields})
    if len(entities) < 2 or len(decoded) < 3:
        return []
    by_ent = {e: [f["path"] for f in fields if f["entity_id"] == e] for e in entities}

    n = len(decoded)
    init_means: dict[str, np.ndarray] = {}
    term_means: dict[str, np.ndarray] = {}
    for e in entities:
        paths = by_ent[e]
        if not paths:
            continue
        ai = np.zeros(n)
        bi = np.zeros(n)
        for s, frames in enumerate(decoded):
            if not frames:
                continue
            start = {v["field_path"]: float(v["value"]) for v in frames[0]["values"]}
            end = {v["field_path"]: float(v["value"]) for v in frames[-1]["values"]}
            ai[s] = float(np.mean([start.get(p, 0.0) for p in paths]))
            bi[s] = float(np.mean([end.get(p, 0.0) for p in paths]))
        init_means[e] = ai
        term_means[e] = bi

    results: list[dict[str, Any]] = []
    for a in entities:
        if a not in init_means:
            continue
        x = init_means[a] - init_means[a].mean()
        sx = float(np.linalg.norm(x))
        for b in entities:
            if a == b or b not in term_means:
                continue
            y = term_means[b] - term_means[b].mean()
            sy = float(np.linalg.norm(y))
            denom = sx * sy
            corr = float(np.dot(x, y) / denom) if denom > 1e-9 else 0.0
            sign = "positive" if corr > 0.05 else "negative" if corr < -0.05 else "neutral"
            results.append({
                "source": a,
                "target": b,
                "strength": abs(corr),
                "sign": sign,
                "correlation": corr,
            })
    return sorted(results, key=lambda x: x["strength"], reverse=True)[:32]
