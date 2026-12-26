"""Original compact tokenizer/encoder + evidence-pair classifier for text entailment (CPU-fast, multilingual-safe)."""
from __future__ import annotations

import hashlib
import torch
import torch.nn as nn

from veritas.contracts import EntailmentOutput
from veritas.text.normalize import tokenize_multilingual

STANCE_LABELS = ("supports", "refutes", "neutral")


class HashingMultilingualTokenizer:
    """Deterministic subword + word hashing tokenizer supporting Latin and Devanagari Unicode."""

    def __init__(self, vocab_size: int = 4096, max_len: int = 64) -> None:
        self.vocab_size = vocab_size
        self.max_len = max_len

    def _bucket(self, token: str) -> int:
        h = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
        return 1 + (int.from_bytes(h, "little") % (self.vocab_size - 1))

    def encode(self, text: str) -> list[int]:
        tokens = tokenize_multilingual(text)
        ids: list[int] = []
        for tok in tokens:
            ids.append(self._bucket(tok))
            if len(tok) >= 4:
                ids.append(self._bucket(tok[:3]))
                ids.append(self._bucket(tok[-3:]))
            if len(ids) >= self.max_len:
                break
        ids = ids[: self.max_len]
        if len(ids) < self.max_len:
            ids.extend([0] * (self.max_len - len(ids)))
        return ids


class EvidencePairClassifier(nn.Module):
    """Original Siamese embedding encoder + pair-interaction classifier (supports / refutes / neutral)."""

    def __init__(self, vocab_size: int = 4096, embed_dim: int = 48, hidden_dim: int = 48, num_classes: int = 3) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh(),
        )
        # [c, e, |c-e|, c*e] -> classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4, 48),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(48, num_classes),
        )

    def _encode_pool(self, ids: torch.Tensor) -> torch.Tensor:
        mask = (ids != 0).unsqueeze(-1).to(torch.float32)
        emb = self.embed(ids)
        pooled = (emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return self.proj(pooled)

    def forward(self, claim_ids: torch.Tensor, ev_ids: torch.Tensor) -> torch.Tensor:
        c = self._encode_pool(claim_ids)
        e = self._encode_pool(ev_ids)
        feat = torch.cat([c, e, (c - e).abs(), c * e], dim=-1)
        return self.classifier(feat)


class EvidencePairVerifierAdapter:
    """Wraps a trained EvidencePairClassifier under the Verifier contract."""

    def __init__(
        self,
        model: EvidencePairClassifier,
        tokenizer: HashingMultilingualTokenizer | None = None,
        *,
        name: str = "veritas_evidence_pair_nn",
        revision: str = "0.1.0",
        is_fixture_model: bool = False,
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer or HashingMultilingualTokenizer()
        self.name = name
        self.revision = revision
        self.is_fixture_model = is_fixture_model
        self.device = device

    @torch.no_grad()
    def verify_pair(self, claim: str, passage: str, language: str = "en") -> EntailmentOutput:
        c_ids = torch.tensor([self.tokenizer.encode(claim)], dtype=torch.long, device=self.device)
        e_ids = torch.tensor([self.tokenizer.encode(passage)], dtype=torch.long, device=self.device)
        probs = torch.softmax(self.model(c_ids, e_ids), dim=-1)[0].cpu().numpy()
        idx = int(probs.argmax())
        stance = STANCE_LABELS[idx]
        return EntailmentOutput(
            stance=stance,
            raw_score=round(float(probs[idx]), 5),
            calibrated_probability=None,
            provider=self.name,
            model_revision=self.revision,
            detail=f"EvidencePairClassifier probabilities: supports={probs[0]:.3f}, refutes={probs[1]:.3f}, neutral={probs[2]:.3f}",
        )
