import numpy as np
import torch

from experiments.ranking import contrast
from experiments.semantic_ranking import benchmarks, objective, pooled, retrieval_stats, task_groups


def test_contrast_batches_preserve_intent_and_separate_evaluation_queries():
    splits,texts = contrast()
    ids = {q:i for i,q in enumerate(texts)}
    seen = set()
    for split,rows in splits.items():
        groups = task_groups(rows,ids)
        assert groups.shape[1:]==(2,4)
        assert len(rows)==24*len(groups)
        assert not seen.intersection(groups.ravel())
        seen.update(groups.ravel())
        identities = {t:k for k,group in enumerate(groups.reshape(-1,4)) for t in group}
        for row in rows:
            same = identities[ids[row["query_a"]]]==identities[ids[row["query_b"]]]
            assert same==(row["label"]=="equivalent")


def test_contrast_loss_prefers_correct_intent_grouping():
    grouped = torch.eye(4).repeat_interleave(4,dim=0).requires_grad_()
    shuffled = grouped.view(2,2,4,4).transpose(1,2).reshape(-1,4)
    good = objective(grouped)
    assert good<objective(shuffled)
    good.backward()
    assert torch.isfinite(grouped.grad).all()


def test_pooling_ignores_padding_and_normalizes():
    h = torch.tensor([[[3.,0.],[0.,4.],[100.,100.]]])
    torch.testing.assert_close(pooled(h,torch.tensor([[1,1,0]])),torch.tensor([[.6,.8]]))


def test_rank_and_floor_are_distinct():
    report = retrieval_stats(np.array([[.81,.4],[.86,.98],[.7,.82]]),
                             np.array([0,0,1]),np.array([False,True,True]))
    assert report["top1"]==2 and report["top5"]==3
    assert report["unseen_top1"]==1 and report["unseen_probes"]==2
    assert report["correct_above_floor"]==report["incorrect_above_floor"]==1


def test_preserve_frozen_scores_and_pair_labels():
    rows = benchmarks()
    assert {name:(len(data),sum(r["label"]=="equivalent" for r in data))
            for name,data in rows.items()} == {
                "pilot":(48,24), "hinglish":(240,120), "adversarial":(25,3), "paws":(512,230)}
