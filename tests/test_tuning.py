"""Unit + simulation tests for app/tuning. Pure stdlib + pytest; no models needed."""
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.tuning.optimizer import (Obs, TuneParams, isotonic_increasing, kish_n, next_thresholds,
                                  optimize_router_threshold, optimize_t_high, optimize_t_low,
                                  propose, step_toward, wilson_bounds)
from app.tuning.store import TuningStore
from app.tuning.tuner import ThresholdTuner, make_canary


def world(center, scale, n, seed=0, lo=0.72, hi=1.0, weight=1.0):
    """Synthetic world: P(answer acceptable | similarity) rises logistically."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        s = rng.uniform(lo, hi)
        p_ok = 1 / (1 + math.exp(-(s - center) / scale))
        out.append(Obs(s, rng.random() < p_ok, weight))
    return out


# ── statistics ───────────────────────────────────────────────────────
def test_wilson_zero_errors_needs_many_samples():
    # "rule of three": ~135+ clean samples are needed to certify 2% at ~95% confidence
    assert wilson_bounds(0.0, 30, 1.645)[1] > 0.05
    assert wilson_bounds(0.0, 150, 1.645)[1] < 0.02


def test_kish_downweights_unequal_weights():
    assert kish_n([1, 1, 1, 1]) == 4
    assert kish_n([10, 1, 1, 1]) < 4


def test_isotonic_is_non_decreasing():
    pts = [(0.1, 1, 1), (0.2, 0, 1), (0.3, 1, 1), (0.4, 0, 1), (0.5, 1, 1)]
    fit = isotonic_increasing(pts)
    assert all(a <= b + 1e-12 for a, b in zip(fit, fit[1:]))


# ── t_high ───────────────────────────────────────────────────────────
def test_t_high_certified_and_safe():
    P = TuneParams()
    obs = world(center=0.80, scale=0.025, n=4000)
    t, status, info = optimize_t_high(obs, P)
    assert status == "certified" and t is not None
    tail = [o for o in obs if o.sim >= t]
    assert sum(not o.ok for o in tail) / len(tail) <= P.ceiling       # observed tail is within ceiling
    assert info["ucb"] <= P.ceiling


def test_t_high_violated_when_everything_is_wrong():
    obs = [Obs(0.9 + 0.1 * random.Random(i).random(), False) for i in range(300)]
    t, status, _ = optimize_t_high(obs, TuneParams())
    assert t is None and status == "violated"


def test_t_high_insufficient_with_little_data():
    t, status, _ = optimize_t_high(world(0.8, 0.025, 20), TuneParams())
    assert t is None and status == "insufficient"


# ── t_low ────────────────────────────────────────────────────────────
def test_t_low_sits_where_verifier_starts_passing():
    P = TuneParams(min_pass_rate=0.5)
    obs = world(center=0.80, scale=0.025, n=4000, hi=0.95)
    t, status, _ = optimize_t_low(obs, 0.95, P)
    assert status == "ok" and 0.77 <= t <= 0.83                          # near the true 0.5 crossing (0.80)


def test_t_low_never_passes():
    obs = [Obs(0.8 + 0.001 * i, False) for i in range(100)]
    t, status, _ = optimize_t_low(obs, 0.95, TuneParams())
    assert t is None and status == "never_passes"


# ── stepping rules ───────────────────────────────────────────────────
def test_step_is_asymmetric_and_bounded():
    P = TuneParams()
    assert step_toward(0.90, 0.99, P, P.t_high_bounds) - 0.90 <= P.max_tighten + 1e-9     # tighten: fast
    assert 0.90 - step_toward(0.90, 0.80, P, P.t_high_bounds) <= P.max_loosen + 1e-9      # loosen: slow
    assert step_toward(0.985, 1.5, P, P.t_high_bounds) <= P.t_high_bounds[1]              # hard bound


def test_gap_is_preserved():
    P = TuneParams()
    prop = propose(world(0.80, 0.025, 3000), 0.82, 0.93, P)
    lo, hi = next_thresholds(prop, 0.82, 0.93, P)
    assert hi - lo >= P.min_gap - 1e-9


# ── router threshold ─────────────────────────────────────────────────
def test_router_threshold_separable_and_degenerate():
    scores = [0.1] * 50 + [0.9] * 50
    labels = [0] * 50 + [1] * 50
    r = optimize_router_threshold(scores, labels, 1e-4, 2e-4, 0.01)
    assert 0.1 < r["tau"] <= 0.9 and r["status"] == "ok"
    flat = [0.81 + 0.0004 * i for i in range(100)]                    # what the current router does
    r2 = optimize_router_threshold(flat, [i % 2 for i in range(100)], 1e-4, 2e-4, 0.01)
    assert r2["status"] == "non_discriminating"


# ── store ────────────────────────────────────────────────────────────
def test_store_roundtrip_and_weights(tmp_path):
    st = TuningStore(str(tmp_path / "t.db"))
    st.add_observation(0.9, True, "verifier", propensity=0.1, request_id="a")
    st.add_observation(0.9, True, "verifier", propensity=0.1, request_id="a")   # duplicate id ignored
    st.add_observation(0.8, False, "judge", request_id="b")
    obs = st.observations()
    assert len(obs) == 2
    by_sim = {round(o.sim, 2): o for o in obs}
    assert abs(by_sim[0.9].weight - 6.0) < 1e-9        # 0.6 confidence / 0.1 propensity
    assert by_sim[0.8].weight == 1.0


# ── end-to-end tuner behaviour ───────────────────────────────────────
class FakeVerifier:
    pass


def feed(tuner, obs, source="verifier"):
    for i, o in enumerate(obs):
        tuner.store.add_observation(o.sim, o.ok, source, 1.0, request_id=f"{source}-{id(obs)}-{i}")


def run_cycles(tuner, n):
    for _ in range(n):
        tuner.retune(force=True)


def test_shadow_mode_never_changes_thresholds(tmp_path):
    t = ThresholdTuner(TuningStore(str(tmp_path / "s.db")), 0.82, 0.97, mode="shadow", verifier=FakeVerifier())
    feed(t, world(0.80, 0.025, 4000))
    run_cycles(t, 10)
    assert t.thresholds() == (0.82, 0.97)
    assert len(t.store.history()) == 10 and all(h[5] == 0 for h in t.store.history())


def test_auto_loosens_slowly_toward_certified_value(tmp_path):
    t = ThresholdTuner(TuningStore(str(tmp_path / "a.db")), 0.82, 0.97, mode="auto", verifier=FakeVerifier())
    obs = world(0.80, 0.025, 4000)
    feed(t, obs)
    target, _, _ = optimize_t_high(t.store.observations(), t.P)
    prev = 0.97
    for _ in range(60):
        t.retune(force=True)
        hi = t.thresholds()[1]
        assert prev - hi <= t.P.max_loosen + 1e-9               # never loosens faster than the cap
        prev = hi
    assert abs(t.thresholds()[1] - target) <= 0.01             # converges to the certified value
    assert t.thresholds()[1] < 0.97


def test_auto_tightens_quickly_when_hits_are_wrong(tmp_path):
    t = ThresholdTuner(TuningStore(str(tmp_path / "b.db")), 0.82, 0.90, mode="auto", verifier=FakeVerifier())
    feed(t, world(center=0.93, scale=0.02, n=4000))            # a world where 0.90 is NOT safe
    t.retune(force=True)
    assert t.thresholds()[1] >= 0.90 + 0.02                    # moved up by a large step in ONE cycle
    run_cycles(t, 5)
    assert t.thresholds()[1] <= t.P.t_high_bounds[1]


def test_insufficient_data_holds_current_values(tmp_path):
    t = ThresholdTuner(TuningStore(str(tmp_path / "c.db")), 0.82, 0.93, mode="auto", verifier=FakeVerifier())
    feed(t, world(0.80, 0.025, 15))
    run_cycles(t, 5)
    assert t.thresholds() == (0.82, 0.93)


def test_canary_blocks_loosening(tmp_path):
    bad = lambda lo, hi: {"wrong_rate": 0.0 if hi >= 0.97 else 0.30, "served": 10, "wrong": 0}
    t = ThresholdTuner(TuningStore(str(tmp_path / "d.db")), 0.82, 0.97, mode="auto",
                       verifier=FakeVerifier(), canary=bad)
    feed(t, world(0.80, 0.025, 4000))
    res = t.retune(force=True)
    assert res["reason"] == "canary_blocked" and t.thresholds() == (0.82, 0.97)


def test_restart_restores_applied_thresholds(tmp_path):
    db = str(tmp_path / "e.db")
    t = ThresholdTuner(TuningStore(db), 0.82, 0.97, mode="auto", verifier=FakeVerifier())
    feed(t, world(0.80, 0.025, 4000))
    run_cycles(t, 5)
    saved = t.thresholds()
    t2 = ThresholdTuner(TuningStore(db), 0.82, 0.97, mode="auto", verifier=FakeVerifier())
    assert t2.thresholds() == saved != (0.82, 0.97)


def test_sampling_rates_and_propensity(tmp_path):
    t = ThresholdTuner(TuningStore(str(tmp_path / "f.db")), 0.82, 0.93, mode="shadow",
                       verifier=FakeVerifier(), audit_rate=0.2, explore_rate=0.1, rng=random.Random(1))
    hits = [t.audit_propensity(0.97, True, 0.82, 0.93) for _ in range(5000)]
    assert abs(sum(h is not None for h in hits) / 5000 - 0.2) < 0.03
    assert set(h for h in hits if h) == {0.2}
    assert t.audit_propensity(0.50, False, 0.82, 0.93) is None          # far below t_low: never audited
    assert t.audit_propensity(0.88, False, 0.82, 0.93) is None          # VERIFY zone: already free


def test_canary_from_pairs():
    pairs = [{"query_a": "a", "query_b": "b", "label": "non_equivalent"},
             {"query_a": "c", "query_b": "d", "label": "equivalent"}]
    vecs = {"a": [1.0, 0.0], "b": [0.99, 0.141], "c": [1.0, 0.0], "d": [0.8, 0.6]}
    can = make_canary(pairs, lambda q: vecs[q], lambda a, b: a == "c")
    assert can(0.80, 0.985)["wrong"] == 1                              # sim(a,b)=0.99 >= t_high -> wrong hit served
    assert can(0.80, 0.995)["wrong"] == 0                              # tighter t_high blocks it


def test_no_premature_tightening_on_thin_evidence(tmp_path):
    # Only ~150 observations: evidence can certify only very high t, but 0.97 is not demonstrably unsafe.
    t = ThresholdTuner(TuningStore(str(tmp_path / "g.db")), 0.82, 0.97, mode="auto", verifier=FakeVerifier())
    feed(t, world(0.80, 0.025, 150))
    run_cycles(t, 5)
    assert t.thresholds()[1] <= 0.97 + 1e-9
