# RouteCache semantic matching study

**Release decision.** Keep the existing fine-tuned DeBERTa-v3-base checkpoint,
its 0.9999 pass threshold, MiniLM and the router at 0.25. Enable guarded
adaptation of the cache similarity thresholds for question matching. The
candidate ranked pairs better but lost substantial coverage. The service
still needs independent evidence of answer correctness.

[Metrics, validation curve and checksums](metrics.json) ·
[Operator guide](../../../docs/TRAINING_AND_TUNING_GUIDE.md#automatic-changes-and-rollback)

## What counts as an error?

A cache lookup can find the right question and still return a bad answer.
The [most recent human audit](../../../data/pairs/tuner_audit_05/review.json)
covered 400 constructed semantic hits, one per entry, before the three
matching fixes. It included 382 correct, seven wrong and 11 insufficient
answers. The same three mismatches count toward the answer failures.

| Human judgment | Failures | Rate | 95% Wilson interval | One-sided 95% upper |
|---|---:|---:|---:|---:|
| Different question | 3/400 | 0.75% | 0.26–2.18% | 1.86% |
| Wrong or insufficient answer | 18/400 | 4.50% | 2.87–7.00% | 6.53% |
| Answer failure given a matching question | 15/397 | 3.78% | 2.30–6.14% | 5.69% |

Only the first row clears the 2% target under the prespecified one-sided
rule. Template similarity can correlate errors. These intervals describe
this sample under a binomial approximation. They give no guarantee about
future traffic. Raising the floor to 0.90 would have removed 34 correct
hits and retained all 18 failures.

## Contrast sets and retraining

The [template bank](../../../data/contrast_sets.json) contains 32 task
families and 20 topics per family. Each instance has two related intents
and four phrasings per intent. Each contributes 12 negatives, including
four same-frame contrasts, and 12 positives. The designed contrasts cover
synonym versus antonym, material versus function, input versus output,
conversion direction, scope, English, Hindi and Hinglish, among others.
Labels describe the requested intent. They are synthetic and may be
ambiguous if one broad answer could address both intents.

| Partition | Family/topic groups | Different | Equivalent |
|---|---:|---:|---:|
| Training | 448 | 5,376 | 5,376 |
| Validation | 96 | 1,152 | 1,152 |
| Test | 96 | 1,152 | 1,152 |
| Total | 640 | 7,680 | 7,680 |

Group assignment precedes pairing. No normalized question crosses splits.
The word *rajma* occurs in separate cooking and regional food tasks.
Twenty-eight families share template structures across splits. String
trimming and energy transfer appear only in validation. Event roles and
river endpoints appear only in test. The 5,120 distinct wordings had no
exact normalized matches in the available previous-question fingerprint
inventory. Related intents and template patterns can still overlap.

On CPU, the run froze the existing encoder and retrained its pooler and
binary classification head using cached first-token features. AdamW used a
learning rate of 0.0002, batch size 128, gradient clipping at 1.0 and seed
51071. Early stopping selected validation binary cross-entropy with minimum
improvement 0.0001 and patience four. Epoch 16 was best (0.18154).
Training stopped after epoch 20 of a possible 30. Eight validation pairs
checked the exported model against the cached feature scores.

| Held-out measure | Existing checkpoint | Retrained head |
|---|---:|---:|
| AUROC | 0.9377 | 0.9677 |
| Average precision | 0.9141 | 0.9663 |
| Binary cross-entropy | 1.2038 | 0.2602 |
| True / false accepts at 0.9999 | 980 / 122 | 4 / 0 |
| True / false accepts with parity rules at 0.9999 | 941 / 88 | 2 / 0 |

These are balanced pair tests without retrieval or a provider. At the
existing cutoff, the retrained head almost always abstains. The original
also has a real weakness on these hard cases, with 88 false accepts among
1,029 accepted pairs after parity checks (8.55%).

### Exploratory recalibration

After seeing the fixed-cutoff coverage loss, a follow-up selected the widest
validation coverage whose nominal one-sided 95% Wilson upper bound stayed
within 2%, keeping tied scores together and applying the same parity checks.
The resulting threshold was 0.9124621153. Validation had 9 mismatches in 810
acceptances. On the same test partition with this cutoff fixed, 5 of 639
acceptances were mismatches (0.78%, nominal upper 1.60%). It retained 634
of 1,152 positives (55.0%). The two unseen families accounted for 195
acceptances with zero mismatches. Remaining errors concerned literature,
quantifiers, causes versus effects and algorithm complexity.

This is an exploratory comparison on a reused test split. Threshold search
and correlated prompts limit the interpretation of the bounds. A fresh
independent audit would be needed before deployment.

As a regression check, the existing checkpoint and updated parity rules
retained all 397 matching pairs in the earlier human audit. The recalibrated
candidate retained 289. Both rejected all three mismatches. The rules were
informed by that audit. This replay scores pairs only and cannot measure
how many bad source answers the current service would deliver.

## Retrieval

Each of 192 held-out intents supplied one index entry and three probes.
Both encoders used normalized vectors and exact dot-product ranking.

| Encoder | Dimensions | Correct first | Recall at 5 | Wrong first at similarity ≥0.82 | Pair AUROC |
|---|---:|---:|---:|---:|---:|
| MiniLM-L6-v2 | 384 | 522/576 (90.63%) | 99.83% | 19 | 0.6425 |
| MPNet-base-v2 | 768 | 528/576 (91.67%) | 100% | 14 | 0.6809 |

MPNet gained six first-place matches and doubled raw vector storage.
Similarity scores need model-specific calibration. Retrieval errors can
still be rejected downstream. CPU timings in the metrics file overlapped
training and should not be treated as a latency benchmark. Retaining MiniLM
also avoids rebuilding existing indexes.

## Automatic controls

The isolated startup check returned HTTP 200 on the home and readiness
pages with an active semantic tuner. The 407-pair development canary
accepted 239 equivalent pairs and zero of the 168 negatives at baseline
(nominal one-sided upper 1.12%). It tests fixed thresholds without retrieval,
adaptive risk or source-answer grading. The constructed cases offer limited
evidence near the boundary. All three control settings accepted the same
239 pairs.

With a temporary empty database, 50 simulated SAFE observations at 0.91
raised the floor from 0.820 to 0.847. Another 50 at 0.83 lowered it to
0.842. The high threshold held at 1.000. Removing the canary triggered
rollback to 0.820 and 1.000 and paused updates. This exercises both directions
under controlled inputs. No live change or production improvement is inferred.
The control used single-query embeddings. The subsequent service smoke test
used batched canary embedding and reproduced the baseline result.

## Future research — factual grounding

For factual answers, retrieve a short passage from a curated, versioned
source before admitting the answer to cache. Store source identity, revision,
retrieval date and supporting passage with each claim. Reject unsupported
or conflicting claims for caching and expire entries when the source changes.
Start with stable, independently checkable facts. Use deterministic checks
for arithmetic and a separate freshness policy for time-sensitive claims.

Compare current admission against grounded admission on fresh, blinded,
human-graded questions. Report pair mismatches, wrong or insufficient answers
among matching questions, abstention, cache coverage, median and p95 latency,
and cost per correct answer. Group repeated paraphrases by source when
estimating uncertainty. Require fresh evidence for the answer-quality target
before automating decisions on that metric. This extension is proposed only.

## Reproduction

Use the release checkpoint, installed project dependencies and locally cached
MiniLM and MPNet models. Choose an unused directory. The study writes only
to that directory. The replay reads existing human labels.

```powershell
$out = "eval/results/contrast_reproduction_01"
foreach ($stage in "prepare","train","embed","calibrate","replay") {
    .\.venv\Scripts\python.exe scripts/contrast_study.py $out --stage $stage
    if ($LASTEXITCODE -ne 0) { throw "Study failed at $stage" }
}
```

Seeded CPU runs can vary with hardware and library versions. The release
uses the original checkpoint. The candidate lives in the study directory.
