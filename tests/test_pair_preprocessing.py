"""Training artifacts determine both offline and production token lengths."""

import queue
from types import SimpleNamespace

import pytest

from app.pair_preprocessing import load_pair_max_length, SETTINGS_FILE
from app.tuning import finetune
from app.verifier import cross_encoder as ce


def worker_length(monkeypatch, folder, mode="score"):
    lengths = []

    def model(name, *, max_length):
        lengths.append(max_length)
        return SimpleNamespace()

    monkeypatch.setattr(ce, "STCrossEncoder", model)
    requests, responses = queue.Queue(), queue.Queue()
    requests.put(None)
    ce._worker_main(str(folder), requests, responses, mode)
    assert responses.empty()
    return lengths[0]


def test_legacy_artifact_uses_calibrated_length_and_nli_keeps_its_length(monkeypatch, tmp_path):
    assert load_pair_max_length(tmp_path) == 96
    assert worker_length(monkeypatch, tmp_path) == 96
    assert worker_length(monkeypatch, tmp_path, mode="nli") == 512


def test_custom_training_length_is_saved_and_used_by_scorer_and_worker(monkeypatch, tmp_path):
    import torch
    import transformers

    lengths = []

    class Batch(dict):
        def to(self, device):
            return self

    class Tokenizer:
        def __call__(self, a, b, **kwargs):
            lengths.append(kwargs["max_length"])
            n = len(a) if isinstance(a, list) else 1
            return Batch(input_ids=torch.ones(n, 3))

        def save_pretrained(self, path):
            pass

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(3, 1)

        def forward(self, input_ids):
            return SimpleNamespace(logits=self.linear(input_ids))

        def save_pretrained(self, path):
            pass

    monkeypatch.setattr(finetune, "_device", lambda: "cpu")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **kw: Tokenizer())
    monkeypatch.setattr(transformers.AutoModelForSequenceClassification, "from_pretrained", lambda *a, **kw: Model())
    checkpoint = tmp_path / "checkpoint"
    finetune.train_cross_encoder([("a", "b", 1.0)], "fake", str(checkpoint), epochs=1, max_length=128)
    scorer = finetune.make_scorer(str(checkpoint))
    assert 0 <= scorer("a", "b") <= 1
    assert lengths == [128, 128]
    assert worker_length(monkeypatch, checkpoint) == 128
    with pytest.raises(ValueError, match="match"):
        finetune.make_scorer(str(checkpoint), max_length=96)


def test_invalid_saved_preprocessing_is_not_silently_ignored(tmp_path):
    (tmp_path / SETTINGS_FILE).write_text('{"max_length": 0}', encoding="utf-8")
    with pytest.raises(ValueError, match="positive"):
        load_pair_max_length(tmp_path)
