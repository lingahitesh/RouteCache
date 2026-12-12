"""
Fine-tune a verifier on your own labelled pairs, then test it on pairs it has never seen.

    python scripts/finetune_verifier.py data/pairs/from_groups.json --dry-run          # check the split, train nothing
    python scripts/finetune_verifier.py data/pairs/from_groups.json --smoke            # 1 epoch on 64 examples: does it run at all?
    python scripts/finetune_verifier.py data/pairs/from_groups.json                    # the real run
    python scripts/finetune_verifier.py data/pairs/from_groups.json --base cross-encoder/quora-distilroberta-base --out models/verifier_ft_quora

The split is by group: pairs that share any query text go to the same side, so the test pairs use questions the model never saw.
Writes data/pairs/ft_train.json and data/pairs/ft_test.json. Compare the baselines on the SAME test pairs:

    python scripts/compare_verifiers.py data/pairs/ft_test.json nli:cross-encoder/nli-MiniLM2-L6-H768 cross_encoder:models/verifier_ft

--extra adds more training-only pairs (for example data/pairs/dev.json with QQP). Never use eval/stress_sets.
To use the result: config verifier type "cross_encoder", model_name "models/verifier_ft", and a pass_threshold from calibrate.py.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.tuning.finetune import load_pairs, make_scorer, refuse_held_out, split_by_group, summary, train_cross_encoder, training_examples  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs", help="the pairs to split into train and test (for example data/pairs/from_groups.json)")
    ap.add_argument("--extra", nargs="*", default=[], help="more pair files used for training only")
    ap.add_argument("--base", default="cross-encoder/nli-MiniLM2-L6-H768")
    ap.add_argument("--out", default="models/verifier_ft")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--test-fraction", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--dry-run", action="store_true", help="only build and report the split")
    ap.add_argument("--smoke", action="store_true", help="1 epoch on 64 examples, to check the setup")
    a = ap.parse_args()

    for p in [a.pairs, *a.extra]:
        refuse_held_out(p)
    pairs = load_pairs(a.pairs)
    train, test = split_by_group(pairs, a.test_fraction, a.seed)
    extra = [p for f in a.extra for p in load_pairs(f)]
    test_texts = {q for p in test for q in (p["query_a"], p["query_b"])}
    extra = [p for p in extra if p["query_a"] not in test_texts and p["query_b"] not in test_texts]   # never train on a test question
    print(f"train: {summary(train)}" + (f" + {len(extra)} extra" if extra else ""))
    print(f"test : {summary(test)}")
    out_pairs = Path("data/pairs")
    out_pairs.mkdir(parents=True, exist_ok=True)
    (out_pairs / "ft_train.json").write_text(json.dumps(train + extra, indent=1, ensure_ascii=False), encoding="utf-8")
    (out_pairs / "ft_test.json").write_text(json.dumps(test, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote data/pairs/ft_train.json and data/pairs/ft_test.json")
    if a.dry_run:
        return 0

    examples = training_examples(train + extra)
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
          f"  python scripts/compare_verifiers.py data/pairs/ft_test.json nli:cross-encoder/nli-MiniLM2-L6-H768 cross_encoder:{a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
