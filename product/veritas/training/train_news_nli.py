"""Fast local NLI per-passage feature extractor + Multi-Passage Evidence Aggregator for AVeriTeC.

Extracts 3-class NLI scores (contradiction, entailment, neutral) per (claim, passage_i) pair
using `cross-encoder/nli-MiniLM2-L6-H768` in eval-only MPS mode (~65s for all 3,441 claims),
combines with leak-free `extract_pair_structured_features` and source-family diversity, and
trains a Multi-Passage Evidence Attention Aggregator for 4-class verdict prediction.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from veritas.models.text_verifier import (
    STRUCT_FEAT_DIM,
    VERDICT_LABELS,
    extract_pair_structured_features,
)
from veritas.training.metrics import temperature_scale
from veritas.training.train_news import (
    VERDICT_TO_IDX,
    _compute_metrics_dict,
    _load_claims_and_retrieval,
    _write_benchmark_predictions,
    set_deterministic_seed,
    sha256_file,
)


def extract_and_cache_nli_pair_features(
    rows: list[dict[str, Any]],
    cache_path: Path,
    *,
    model_name: str = "cross-encoder/nli-MiniLM2-L6-H768",
    max_passages: int = 5,
    max_length: int = 224,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    if cache_path.exists():
        d = np.load(cache_path)
        if int(d["n_claims"]) == len(rows):
            return {k: d[k] for k in d.files}

    t0 = time.perf_counter()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()

    n = len(rows)
    # Per-passage: [contra_prob, entail_prob, neutral_prob, contra_logit, entail_logit, neutral_logit, ret_score, valid] (8) + struct (14) = 22
    pair_feats = np.zeros((n, max_passages, 8 + STRUCT_FEAT_DIM), dtype=np.float32)
    summary_feats = np.zeros((n, 14), dtype=np.float32)

    flat_pairs: list[tuple[int, int, str, str]] = []
    for ci, r in enumerate(rows):
        claim = r["claim"]
        retrieved = (r.get("retrieved") or [])[:max_passages]
        for pi, p in enumerate(retrieved):
            txt = (p.get("text") or "").strip()
            if not txt:
                continue
            ret_s = float(p.get("retrieval_score", 0.0))
            sf = extract_pair_structured_features(claim, txt, retrieval_score=ret_s, has_evidence=True)
            pair_feats[ci, pi, 6] = math.tanh(max(0.0, ret_s))
            pair_feats[ci, pi, 7] = 1.0
            pair_feats[ci, pi, 8:] = np.asarray(sf, dtype=np.float32)
            flat_pairs.append((ci, pi, claim, txt))

    print(f"Extracting NLI features for {len(flat_pairs)} (claim, passage) pairs on {device}...", flush=True)
    with torch.no_grad():
        for start in range(0, len(flat_pairs), batch_size):
            chunk = flat_pairs[start : start + batch_size]
            enc = tokenizer(
                [x[2] for x in chunk],
                [x[3] for x in chunk],
                padding="max_length",
                truncation=True,
                max_length=192,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits.float()
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            logits_np = logits.cpu().numpy()
            for idx_in_chunk, (ci, pi, _, _) in enumerate(chunk):
                pair_feats[ci, pi, 0:3] = probs[idx_in_chunk]
                pair_feats[ci, pi, 3:6] = logits_np[idx_in_chunk]
            if (start // batch_size) % 50 == 0:
                print(f"  NLI extracted {min(start + batch_size, len(flat_pairs))}/{len(flat_pairs)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    if device == "mps":
        torch.mps.empty_cache()

    # Compute cross-passage summary features (conflict, support, insufficiency, source diversity)
    for ci, r in enumerate(rows):
        retrieved = (r.get("retrieved") or [])[:max_passages]
        valid = pair_feats[ci, :, 7] > 0.5
        if not np.any(valid):
            continue
        probs = pair_feats[ci, valid, 0:3]  # (K, 3) -> 0:contra, 1:entail, 2:neutral
        rets = pair_feats[ci, valid, 6]
        max_c = float(probs[:, 0].max())
        max_e = float(probs[:, 1].max())
        min_n = float(probs[:, 2].min())
        mean_c = float(probs[:, 0].mean())
        mean_e = float(probs[:, 1].mean())
        mean_n = float(probs[:, 2].mean())
        # Source-family diversity for entail vs contra
        fams = [(p.get("source_family") or f"f_{i}").lower() for i, p in enumerate(retrieved)]
        entail_fams = {f for f, pr in zip(fams, probs) if pr[1] > 0.45 and pr[1] > pr[0]}
        contra_fams = {f for f, pr in zip(fams, probs) if pr[0] > 0.45 and pr[0] > pr[1]}
        conflict_prod = max_e * max_c
        decisive_max = max(max_e, max_c)
        summary_feats[ci] = np.array([
            max_c, max_e, min_n,
            mean_c, mean_e, mean_n,
            conflict_prod,
            decisive_max,
            max_e - max_c,
            float(len(entail_fams)) / max_passages,
            float(len(contra_fams)) / max_passages,
            float(len(retrieved)) / max_passages,
            float(rets.max()),
            float(rets.mean()),
        ], dtype=np.float32)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        n_claims=np.array([n], dtype=np.int64),
        pair_feats=pair_feats,
        summary_feats=summary_feats,
    )
    print(f"Cached NLI features to {cache_path} in {time.perf_counter()-t0:.2f}s", flush=True)
    return {"pair_feats": pair_feats, "summary_feats": summary_feats}


class MultiPassageNLIAggregator(nn.Module):
    """Attention-based multi-passage NLI + structured-feature aggregator for 4-class verdicts."""

    def __init__(self, pair_dim: int = 22, summary_dim: int = 14, hidden: int = 64, num_classes: int = 4, dropout: float = 0.25) -> None:
        super().__init__()
        self.pair_enc = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden, hidden),
            nn.GELU(),
        )
        self.attn = nn.Linear(hidden, 1)
        self.sum_enc = nn.Sequential(
            nn.LayerNorm(summary_dim),
            nn.Linear(summary_dim, hidden),
            nn.GELU(),
        )
        # Pooled attn + max pool + summary -> classifier
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 3),
            nn.Dropout(dropout),
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, pair_x: torch.Tensor, sum_x: torch.Tensor) -> torch.Tensor:
        valid = (pair_x[:, :, 7] > 0.5)  # (B, K)
        h = self.pair_enc(pair_x)  # (B, K, H)
        scores = self.attn(h).squeeze(-1).masked_fill(~valid, -1e9)
        w = torch.softmax(scores, dim=-1) * valid.to(h.dtype)
        w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        ctx = torch.bmm(w.unsqueeze(1), h).squeeze(1)
        h_masked = h.masked_fill(~valid.unsqueeze(-1), -1e4)
        h_max = h_masked.max(dim=1).values
        has_any = valid.any(dim=1, keepdim=True)
        h_max = torch.where(has_any, h_max, torch.zeros_like(h_max))
        s = self.sum_enc(sum_x)
        return self.head(torch.cat([ctx, h_max, s], dim=-1))


def train_aggregator(
    rows: list[dict[str, Any]],
    feats: dict[str, np.ndarray],
    *,
    seed: int = 17,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 2e-3,
    ckpt_dir: Path | None = None,
    out_pred_path: Path | None = None,
) -> dict[str, Any]:
    set_deterministic_seed(seed)
    pair_feats = feats["pair_feats"]
    summary_feats = feats["summary_feats"]

    idx_by_split: dict[str, list[int]] = {"train": [], "dev": [], "calibration": [], "test": []}
    for i, r in enumerate(rows):
        if r["split"] in idx_by_split:
            idx_by_split[r["split"]].append(i)

    def _make_tensors(idxs: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        px = torch.from_numpy(pair_feats[idxs])
        sx = torch.from_numpy(summary_feats[idxs])
        y = torch.tensor([VERDICT_TO_IDX[rows[i]["label"]] for i in idxs], dtype=torch.long)
        return px, sx, y

    tr_px, tr_sx, tr_y = _make_tensors(idx_by_split["train"])
    dv_px, dv_sx, dv_y = _make_tensors(idx_by_split["dev"])
    ca_px, ca_sx, ca_y = _make_tensors(idx_by_split["calibration"])
    te_px, te_sx, te_y = _make_tensors(idx_by_split["test"])

    g = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(TensorDataset(tr_px, tr_sx, tr_y), batch_size=batch_size, shuffle=True, generator=g)

    model = MultiPassageNLIAggregator()
    counts = Counter(tr_y.tolist())
    total = len(tr_y)
    weights = torch.tensor([math.sqrt(total / max(1, 4 * counts.get(i, 1))) for i in range(4)], dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.03)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for px, sx, y in tr_loader:
            opt.zero_grad()
            loss = criterion(model(px, sx), y)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
        sched.step()
        model.eval()
        with torch.no_grad():
            dv_logits = model(dv_px, dv_sx).numpy()
        dv_pred = dv_logits.argmax(axis=1)
        dv_acc = float((dv_pred == dv_y.numpy()).mean())
        dv_f1 = float(f1_score(dv_y.numpy(), dv_pred, average="macro", zero_division=0))
        sel = 0.5 * dv_acc + 0.5 * dv_f1
        history.append({"epoch": ep, "dev_acc": round(dv_acc, 4), "dev_macro_f1": round(dv_f1, 4)})
        if sel > best_score:
            best_score = sel
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        ca_logits = model(ca_px, ca_sx).numpy()
        dv_logits = model(dv_px, dv_sx).numpy()
        te_logits = model(te_px, te_sx).numpy()

    temp = temperature_scale(ca_logits, ca_y.numpy())

    def _eval(idxs: list[int], logits: np.ndarray) -> tuple[dict[str, Any], list[str], list[list[str]]]:
        scaled = logits / max(0.05, temp)
        scaled -= scaled.max(axis=1, keepdims=True)
        ex = np.exp(scaled)
        probs = ex / ex.sum(axis=1, keepdims=True)
        preds = [VERDICT_LABELS[int(i)] for i in probs.argmax(axis=1)]
        split_rows = [rows[i] for i in idxs]
        ev_ids = [[p["passage_id"] for p in (r.get("retrieved") or []) if p.get("passage_id")] for r in split_rows]
        m = _compute_metrics_dict(
            [r["label"] for r in split_rows],
            preds,
            VERDICT_LABELS,
            pred_evidence_ids=ev_ids,
            gold_evidence_ids=[set(r.get("gold_evidence_ids") or []) for r in split_rows],
            probs=probs,
        )
        return m, preds, ev_ids

    dev_m, _, _ = _eval(idx_by_split["dev"], dv_logits)
    test_m, test_preds, test_ev_ids = _eval(idx_by_split["test"], te_logits)

    ckpt_sha = None
    ckpt_path_str = None
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"nli_agg_seed{seed}.pt"
        torch.save({
            "arch": "nli_minilm2_agg",
            "seed": seed,
            "temperature": temp,
            "model_state": model.state_dict(),
        }, ckpt_path)
        ckpt_sha = sha256_file(ckpt_path)
        ckpt_path_str = str(ckpt_path)

    if out_pred_path is not None and ckpt_sha is not None:
        _write_benchmark_predictions(
            out_pred_path,
            [rows[i] for i in idx_by_split["test"]],
            test_preds,
            test_ev_ids,
            ckpt_sha,
            seed,
        )

    return {
        "model": "nli_minilm2_agg",
        "seed": seed,
        "params": sum(p.numel() for p in model.parameters()),
        "temperature": round(float(temp), 4),
        "checkpoint": ckpt_path_str,
        "checkpoint_sha256": ckpt_sha,
        "dev": dev_m,
        "test": test_m,
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--processed-dir", type=Path, default=Path("product/datasets/news/processed"))
    p.add_argument("--cache-name", type=str, default="hybrid_top5.jsonl")
    p.add_argument("--feat-cache", type=Path, default=Path("product/.cache/news_nli_pair_features.npz"))
    p.add_argument("--ckpt-dir", type=Path, default=Path("product/.cache/models/news"))
    p.add_argument("--seeds", type=int, nargs="+", default=[17, 43, 89])
    p.add_argument("--out-json", type=Path, default=Path("product/reports/news_nli_agg.json"))
    args = p.parse_args()

    rows = _load_claims_and_retrieval(
        args.processed_dir / "claims.jsonl",
        args.processed_dir / args.cache_name,
    )
    feats = extract_and_cache_nli_pair_features(rows, args.feat_cache)
    results = []
    for seed in args.seeds:
        res = train_aggregator(rows, feats, seed=seed, ckpt_dir=args.ckpt_dir)
        results.append(res)
        print(f"[news-nli-agg seed={seed}] dev_acc={res['dev']['accuracy']} dev_f1={res['dev']['macro_f1']} test_acc={res['test']['accuracy']} test_f1={res['test']['macro_f1']}", flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
