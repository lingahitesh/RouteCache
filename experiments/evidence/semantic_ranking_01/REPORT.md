# Semantic retrieval and verification

The retrained MiniLM ranked 558 of 576 intended entries first, up from 522. Its pair AUROC reached 0.901 on constructed contrasts. Two question families entirely absent from training remained difficult at 0.643. The experiment left the serving encoder, router, verifier, cache index and tuner unchanged.

[Metrics, selection history and export checksums](metrics.json) · [Experiment](../../semantic_ranking.py) · [Original projection results](../../../release/research_evidence/ranking_01/metrics.json)

## Retrieval

| Measure | Original MiniLM | Earlier projection | Retrained MiniLM |
|---|---:|---:|---:|
| Test AUROC, 2,304 supplied pairs | 0.643 | 0.845 | 0.901 |
| New topics in familiar families | 0.719 | 0.976 | 0.967 |
| Two unseen families | 0.559 | 0.581 | 0.643 |
| Average precision, all pairs | 0.612 | 0.845 | 0.851 |
| Correct first, 576 probes | 522 | 518 | 558 |
| Correct among first five | 575 | 576 | 576 |

The AUROC gain over original MiniLM was 0.258, with a paired 95% bootstrap interval of 0.222–0.292. In the two unseen families the gain was 0.085 (0.068–0.107). The 2,000 draws resampled whole family/topic combinations, 96 overall or 40 in the unseen subset. Shared templates limit generalization. The unseen interval describes topics within those two families only.

At a fixed cosine floor of 0.82, correct first choices above the floor increased from 391 to 445 and incorrect ones fell from 19 to zero. The remaining 131 probes fell below the floor. This diagnostic excludes request-specific risk, eligibility checks and verification. It cannot establish a production wrong-hit rate.

| Method | Correct first, all 576 | Correct first, unseen 240 |
|---|---:|---:|
| Original encoder | 522 | 216 |
| Original plus DeBERTa on best two | 535 | 239 |
| Original plus DeBERTa on best five | 529 | 239 |
| Retrained encoder | 558 | 222 |
| Retrained plus DeBERTa on best two | 555 | 239 |
| Retrained plus DeBERTa on best five | 530 | 239 |

The verifier scored each shortlisted pair and the highest logit won. Reranking two candidates requires 1,152 pair scores and reranking five requires 2,880. This experiment forces a first choice. The service can decline to reuse a candidate.

## Transfer to earlier tests

| Set | Original cosine | Retrained cosine | Original MiniLM NLI | DeBERTa-v3 NLI | Existing fine-tuned verifier | Verifier plus v3 NLI |
|---|---:|---:|---:|---:|---:|---:|
| Pilot, 48 | 0.101 | 0.149 | 0.476 | 0.729 | 0.958 | 0.936 |
| Hinglish, 240 | 0.584 | 0.605 | 0.673 | 0.802 | 0.925 | 0.940 |
| Adversarial, 25 | 0.439 | 0.424 | 0.909 | 1.000 | 1.000 | 1.000 |
| PAWS, 512 | 0.662 | 0.658 | 0.685 | 0.814 | 0.813 | 0.819 |

All entries are pair AUROCs. The NLI value uses the lower entailment probability across both directions. The last column adds one quarter of the new NLI log-odds to the existing verifier log-odds after clipping each probability to [0.000001, 0.999999]. The combination is an experimental ranking score. The prior PAWS-specific order classifier with NLI reached 0.926 using 49,401 additional in-domain examples. The adversarial set contains only three positives.

## Historical human judgments

| Audit | Matching / all | Original AUROC | Retrained AUROC | Matching above 0.82, before → after | Mismatches above 0.82, before → after |
|---|---:|---:|---:|---:|---:|
| 02 | 175/201 | 0.827 | 0.849 | 154 → 150 | 20 → 11 |
| 03 | 290/300 | 0.911 | 0.961 | 290 → 284 | 10 → 1 |
| 04 | 383/400 | 0.886 | 0.912 | 383 → 381 | 17 → 5 |
| 05 | 397/400 | 0.529 | 1.000 | 397 → 394 | 3 → 0 |

These audits used human question-equivalence labels on previously selected candidates. They include different sampling rules and very few mismatches. The scores describe those pairs only. They do not grade the cached answer or identify which candidate a new live index would retrieve. No normalized query in these four audits or the transfer tests exactly matched the new contrast training queries.

## Training and reproduction

We used the existing contrast split with 10,752 training pairs, 2,304 validation pairs and 2,304 test pairs. The first four MiniLM blocks and token embeddings were frozen. We trained the final two blocks in batches of 12 topics, each containing two intents and four variants per intent. The loss separates close but opposing intents, contrasts other queries in the batch and penalizes large movement away from the original embeddings.

The training limit was 12 epochs, with patience three. Selection combined validation pair AUROC (45%), validation AUROC on separate unfamiliar families (25%) and first-result accuracy (30%). Epoch 12 won. The experimental encoder was exported as a standalone Sentence Transformers directory. On reload the largest absolute difference across 768 held-out vectors was below 0.000001.

Run from the repository root with the sentence encoder and both DeBERTa models available locally. Use a new directory for each run. The scripts make no provider calls.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = "4"
$run = "eval/results/semantic_ranking_replay_01"
foreach ($stage in "train","transfer","audit","rerank","nli","intervals","export") {
    .\.venv\Scripts\python.exe -B -m experiments.semantic_ranking $run $stage
    if ($LASTEXITCODE -ne 0) { throw "Failed during $stage" }
}
```

Keep the router on its original MiniLM features. A future retrieval trial should use a separate index built with the experimental encoder, fresh traffic, recalibrated thresholds and human review of changed decisions. Reusing the old vectors or replacing the shared embedding model would invalidate the comparison.
