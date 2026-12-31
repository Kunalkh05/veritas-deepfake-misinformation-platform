"""Exercise original-engine improvements independently of optional PyTorch."""
import math
import sys
from types import SimpleNamespace

import pytest

from veritas.engine import Engine
from veritas.models.image_consensus import consensus_margin, decision_margin
from veritas.retrieval.bm25 import BM25EvidenceProvider, _PassageIndex, _bm25_scores, _tokens
from veritas.retrieval.store import VeritasStore
from veritas.training.image_balance import source_weights


def test_snapshot_isolation_and_external_changes(tmp_path, monkeypatch):
    path = tmp_path / "ev.sqlite"
    store = VeritasStore(path)
    writer = VeritasStore(path)
    provider = BM25EvidenceProvider(store)
    reads = []
    fetch = store.fetch_all_passages

    def watched(**kwargs):
        reads.append(kwargs)
        return fetch(**kwargs)

    monkeypatch.setattr(store, "fetch_all_passages", watched)
    for i in range(4):
        writer.upsert_document(source_id=f"background{i}", passages=[{"text": f"Pune rail news {i}"}])
    writer.upsert_document(source_id="a", passages=[{"text": "Nagpur railway news"}])
    writer.upsert_document(source_id="b", is_fixture=True, passages=[{"text": "Nagpur hockey news"}])
    def sources(**kw):
        return {e.source_id for e in provider.retrieve("Nagpur", **kw)[0]}
    assert sources() == sources() == {"a"}
    assert len(reads) == 1
    assert sources(include_fixtures=True) == {"a", "b"}
    assert sources() == {"a"}
    assert sources(extra_passages=[{"source_id": "private", "text": "Nagpur private note"}]) == {"private", "a"}
    assert sources() == {"a"}
    writer.upsert_document(source_id="a", passages=[{"text": "Pune railway news"}])
    assert not sources()
    writer.upsert_document(source_id="c", passages=[{"text": "Nagpur market"}])
    assert sources() == {"c"}
    with writer._connect() as con:
        con.execute("UPDATE documents SET is_fixture=1 WHERE source_id='c'")
    assert not sources()
    assert sources(include_fixtures=True) == {"b", "c"}
    with writer._connect() as con:
        con.execute("DELETE FROM passages")
    assert not sources(include_fixtures=True)


def test_sparse_matches_reference():
    texts = ["metro not open", "नागपुर में मेट्रो", "metro", "metro", "old denial", "the", "metro open"] * 10
    index = _PassageIndex([{"text": x} for x in texts])
    for query in ["metro metro", "मेट्रो", "", "not metro", "denial", "unknown", "metro open"]:
        tokens = _tokens(query)
        docs = [_tokens(s) for s in texts]
        expansion = ["not", "old", "नहीं"]
        base = _bm25_scores(tokens, docs)
        contra = _bm25_scores(tokens + expansion, docs)
        ranked, scores = index.rank(tokens, expansion)
        expected = sorted((i for i, b in enumerate(base) if b >= 0.35),
                          key=lambda i: -max(base[i], 0.85 * contra[i]))
        assert ranked == expected
        assert [scores.get(i, 0) for i in range(len(texts))] == pytest.approx(base)


def test_training_weights():
    rows = [{"split": "train", "id": str(i), "label": "synthetic" if i >= 4 else "camera",
             "generator": "A" if i < 7 else "B"} for i in range(8)]
    weights = source_weights(rows)
    assert sum(weights.values()) == pytest.approx(8)
    assert weights["7"] == pytest.approx(weights["4"] * 3)
    assert sum(weights[str(i)] for i in range(4)) == pytest.approx(4)
    with pytest.raises(ValueError):
        source_weights(rows + [{"split": "test"}])
    with pytest.raises(ValueError):
        source_weights(rows[:4])


def test_engine_checkpoint_routing(monkeypatch, tmp_path):
    manifest = SimpleNamespace(asset_id="local", revision="v1")
    model = SimpleNamespace()
    path = tmp_path / "test.pt"
    def image_loader(p, **kw):
        assert p == path and kw == dict(name="local", revision="v1", fuse_eval=True)
        return model
    monkeypatch.setitem(sys.modules, "veritas.models.image_forensics", SimpleNamespace(load_image_detector=image_loader))
    monkeypatch.setitem(sys.modules, "veritas.models.audio_forensics", SimpleNamespace(load_audio_checkpoint=lambda p: model))
    assert Engine._load_image_cnn(manifest, path) is model
    assert Engine._load_audio_cnn(manifest, path) is model
    assert (model.name, model.revision) == ("local", "v1")


def test_margins():
    assert decision_margin(0, math.log(3) * 0.8, 0.8, 0.75) == pytest.approx(0)
    assert consensus_margin([0.1, -0.2, 0.7]) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        consensus_margin([math.nan])
