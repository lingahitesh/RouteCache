"""Use small local pairs and stand-in models to exercise both training commands."""

import json
from pathlib import Path

import pytest

from app.tuning import finetune
from scripts import finetune_verifier as cli


@pytest.fixture
def training(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = [{"query_a": f"question {i}", "query_b": f"other {i}",
             "label": "equivalent" if i % 2 else "different"} for i in range(8)]
    Path("input.json").write_text(json.dumps(rows))
    old = Path("data/pairs")
    old.mkdir(parents=True)
    for name in ("ft_train.json", "ft_test.json", "ft_oof_scores.json"):
        (old / name).write_bytes(b"prior data")
    calls = []

    def train(examples, base, output, *args, **kwargs):
        path = Path(output)
        path.mkdir(parents=True, exist_ok=False)
        (path / "weights").write_bytes(b"new model")
        calls.append(path)

    monkeypatch.setattr(cli, "train_cross_encoder", train)
    monkeypatch.setattr(cli, "make_scorer", lambda path: lambda a, b: 0.5)

    def run(*args):
        monkeypatch.setattr("sys.argv", ["finetune_verifier.py", "input.json", "--out", "model", *args])
        return cli.main()

    yield run, calls
    for name in ("ft_train.json", "ft_test.json", "ft_oof_scores.json"):
        assert (old / name).read_bytes() == b"prior data"


@pytest.mark.parametrize("options", [(), ("--cv", "2")])
def test_dry_runs_create_nothing(training, options):
    run, calls = training
    before = set(Path.cwd().rglob("*"))
    assert run("--dry-run", *options) == 0
    assert not calls and set(Path.cwd().rglob("*")) == before


def test_split_saved_separately_and_existing_model_refused(training):
    run, calls = training
    assert run("--smoke") == 0
    splits = [json.loads(Path("model_pairs", name).read_text()) for name in ("ft_train.json", "ft_test.json")]
    assert all(splits) and sum(map(len, splits)) == 8
    with pytest.raises(FileExistsError):
        run("--smoke")
    assert calls == [Path("model")]


def test_cv_cleans_only_its_own_models_and_preserves_scores(training):
    run, calls = training
    prior = Path("model_cv1")
    prior.mkdir()
    (prior / "keep").write_bytes(b"prior model")
    assert run("--cv", "2", "--score-all", "--smoke") == 0
    assert len(calls) == 2 and all(not p.exists() for p in calls)
    assert (prior / "keep").read_bytes() == b"prior model"
    path = Path("model_pairs/ft_oof_scores.json")
    assert len(json.loads(path.read_text())) == 8
    with pytest.raises(FileExistsError):
        run("--cv", "2", "--smoke")
    assert len(calls) == 2
    with pytest.raises(FileExistsError):
        finetune.save_scores(path, [], [])
    assert len(json.loads(path.read_text())) == 8


def test_failed_fold_releases_temporary_files(training, monkeypatch):
    run, calls = training

    def fail(_):
        raise RuntimeError("model failed")

    monkeypatch.setattr(cli, "make_scorer", fail)
    with pytest.raises(RuntimeError, match="model failed"):
        run("--cv", "2")
    assert len(calls) == 1 and not calls[0].exists()
    assert not list(Path("model_pairs").iterdir())


def test_training_refuses_existing_checkpoint_before_loading_models(tmp_path):
    prior = tmp_path / "model.safetensors"
    prior.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        finetune.train_cross_encoder([], "unused", str(tmp_path))
    assert prior.read_bytes() == b"original"


@pytest.mark.parametrize("options", [(), ("--cv", "2")])
def test_held_out_extra_is_blocked_before_training(training, options):
    run, calls = training
    path = Path("eval/results/run/pairs.json")
    path.parent.mkdir(parents=True)
    path.write_bytes(Path("input.json").read_bytes())
    with pytest.raises(SystemExit, match="held-out"):
        run(*options, "--extra", str(path))
    assert not calls and not Path("model_pairs").exists()
