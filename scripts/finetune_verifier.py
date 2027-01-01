"""Train and evaluate a cross-encoder on query-disjoint groups.

    python scripts/finetune_verifier.py data/pairs/from_groups.json --dry-run
    python scripts/finetune_verifier.py data/pairs/from_groups.json --smoke
    python scripts/finetune_verifier.py data/pairs/from_groups.json --cv 5 --out models/verifier_run_01

Use a new --out path for each run. The adjacent <out>_pairs directory
holds the split or out-of-fold scores. Dry runs write nothing.
Only development pairs are eligible for --extra.
"""
import argparse
import json
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.tuning.finetune import load_pairs, make_scorer, split_by_group, summary, train_cross_encoder, training_examples  # noqa: E402


def new_pair_directory(output):
    checkpoint = Path(output)
    if checkpoint.exists() or checkpoint.is_symlink():
        raise FileExistsError(f"Choose a new checkpoint path. Already exists: {checkpoint}")
    directory = checkpoint.with_name(checkpoint.name + "_pairs")
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def run_cv(a, pairs) -> int:
    from app.risk.parity import candidate_conflict
    from app.tuning.compare import compare, format_comparison
    from app.tuning.finetune import group_folds, out_of_fold_scores, save_scores, load_score_lookup
    from config.config import load_config

    extra = [p for f in a.extra for p in load_pairs(f)]
    print(f"{summary(pairs)}; {a.cv}-fold by group" + (f"; {len(extra)} extra training pairs" if extra else ""))
    if a.dry_run:
        for i, fold in enumerate(group_folds(pairs, a.cv, a.seed), 1):
            print(f"  fold {i}: {summary([pairs[j] for j in fold])}")
        return 0

    directory = new_pair_directory(a.out)
    scores_path = directory / "ft_oof_scores.json"

    def train_fn(train, n):
        texts_held = {q for p in pairs for q in (p["query_a"], p["query_b"])} - {q for p in train for q in (p["query_a"], p["query_b"])}
        ex = [p for p in extra if p["query_a"] not in texts_held and p["query_b"] not in texts_held]
        scratch = fold.enter_context(TemporaryDirectory(dir=directory, prefix=f"fold-{n}-"))
        out = str(Path(scratch) / "checkpoint")
        examples = training_examples(train + ex)[:64] if a.smoke else training_examples(train + ex)
        train_cross_encoder(examples, a.base, out, 1 if a.smoke else a.epochs, a.lr, a.batch_size, seed=a.seed,
                            on_epoch=lambda e, loss: print(f"    epoch {e}: loss {loss:.4f}"))
        return out

    # Release each temporary model after scoring, including on a failed fold.
    with ExitStack() as fold:
        scores = out_of_fold_scores(
            pairs, a.cv, train_fn, make_scorer, a.seed,
            skip=None if a.score_all else lambda p: bool(candidate_conflict(p["query_a"], p["query_b"])),
            cleanup=lambda _: fold.close(), log=print,
        )
    save_scores(scores_path, pairs, scores)
    print(f"wrote {scores_path}")
    lookup = load_score_lookup(scores_path)
    for ceiling in (load_config().decision.wrong_hit_ceiling, 0.05, 0.10):
        print(format_comparison(compare(pairs, {f"fine-tuned, out-of-fold ({a.cv} folds)": lookup}, ceiling), ceiling))
    if a.smoke:
        print("Smoke run finished.")
        return 0
    print("\nTraining the final model on all pairs ...")
    train_cross_encoder(training_examples(pairs + extra), a.base, a.out, a.epochs, a.lr, a.batch_size, seed=a.seed,
                        on_epoch=lambda e, loss: print(f"  epoch {e}: loss {loss:.4f}"))
    print(f"saved to {a.out}\n\nChoose thresholds from the out-of-fold scores (honest), for example:\n"
          f'  python scripts/calibrate.py "{a.pairs}" --scores "{scores_path}" --ceiling 0.05')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", help="the pairs to split into train and test (for example data/pairs/from_groups.json)")
    ap.add_argument("--extra", nargs="*", default=[], help="more pair files used for training only")
    ap.add_argument("--base", default="cross-encoder/nli-MiniLM2-L6-H768")
    ap.add_argument("--out", help="New checkpoint path, with split or scores in <out>_pairs")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--test-fraction", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--cv", type=int, default=0, help="K-fold by group: score every pair with a model that never saw it (about K+1 times the training time)")
    ap.add_argument("--score-all", action="store_true", help="with --cv: also score the pairs the parity guard stops (needed for calibrate.py --no-guard); default skips them")
    ap.add_argument("--dry-run", action="store_true", help="only build and report the split")
    ap.add_argument("--smoke", action="store_true", help="1 epoch on 64 examples, to check the setup")
    a = ap.parse_args()

    if a.out is None:
        a.out = "models/verifier_ft_smoke" if a.smoke else "models/verifier_ft"
    pairs = load_pairs(a.pairs)
    if a.cv:
        return run_cv(a, pairs)
    train, test = split_by_group(pairs, a.test_fraction, a.seed)
    extra = [p for f in a.extra for p in load_pairs(f)]
    test_texts = {q for p in test for q in (p["query_a"], p["query_b"])}
    extra = [p for p in extra if p["query_a"] not in test_texts and p["query_b"] not in test_texts]   # never train on a test question
    print(f"train: {summary(train)}" + (f" + {len(extra)} extra" if extra else ""))
    print(f"test : {summary(test)}")
    if a.dry_run:
        return 0

    examples = training_examples(train + extra)
    out_pairs = new_pair_directory(a.out)
    for filename, rows in (("ft_train.json", train + extra), ("ft_test.json", test)):
        with (out_pairs / filename).open("x", encoding="utf-8") as stream:
            json.dump(rows, stream, indent=1, ensure_ascii=False)
    print(f"wrote train and test pairs under {out_pairs}")
    if a.smoke:
        examples, a.epochs = examples[:64], 1
    print(f"training {a.base} on {len(examples)} examples (both orders), {a.epochs} epochs ...")
    train_cross_encoder(examples, a.base, a.out, a.epochs, a.lr, a.batch_size, seed=a.seed,
                        on_epoch=lambda e, loss: print(f"  epoch {e}: training loss {loss:.4f}"))
    print(f"saved to {a.out}")
    if a.smoke:
        print("Smoke run finished: the setup works. Run again without --smoke.")
        return 0

    from app.tuning.compare import compare, format_comparison
    from config.config import load_config
    scorer = make_scorer(a.out)
    for ceiling in (load_config().decision.wrong_hit_ceiling, 0.10):
        print(format_comparison(compare(test, {f"fine-tuned ({a.out})": scorer}, ceiling), ceiling))
    print("\nNow run the baselines on the same test pairs:\n"
          f'  python scripts/compare_verifiers.py "{out_pairs / "ft_test.json"}" nli:cross-encoder/nli-MiniLM2-L6-H768 "cross_encoder:{a.out}"')
    return 0


if __name__ == "__main__":
    sys.exit(main())
