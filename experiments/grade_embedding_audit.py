"""Apply the M review to private snapshots of the two MiniLM trials."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile

from app.tuning.optimizer import TuneParams, wilson_bounds
from app.tuning.store import TuningStore
from experiments.embedding_audit import ARMS, load, digest, save, sample, sources

RAW = Path("eval/results/live_embedding_02")
LABELS = Path("data/pairs/live_embedding_02/review.json")
# Separate reuse audit of the frozen invitation drafts, keyed by original source.
EVENTS = {
    39: "Saturday or Sunday hours", 45: "Saturday at 9 am", 63: "Saturday at 10 am",
    87: "March 15 at 18:00 in the schoolyard", 101: "Friday at 5 pm in the auditorium",
    107: "Saturday at 3 pm in the library", 180: "Saturday at 10 in the community room",
    207: "April 12 in the Student Union lobby", 238: "May 15 in the common room",
    312: "Saturday at Old Library Hall", 344: "March 15 at Centro Civico",
    392: "June 15 in the downtown park", 414: "Saturday at 9 am", 428: "March 15 at City Hall",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rate(k, n):
    p = k / n
    return dict(errors=k, n=n, rate=p, interval95=wilson_bounds(p, n, 1.959963984540054),
                upper95=wilson_bounds(p, n, TuneParams().z)[1])


def metrics(rows):
    def count(predicate):
        return rate(sum(predicate(r) for r in rows), len(rows))

    return dict(answer_failure=count(lambda r: r["answer_level_verdict"] != "correct"),
                wrong=count(lambda r: r["answer_level_verdict"] == "wrong"),
                insufficient=count(lambda r: r["answer_level_verdict"] == "insufficient"),
                mismatch=count(lambda r: r["label"] == "different"),
                event_sensitivity=count(lambda r: r["answer_level_verdict"] != "correct"
                                        or r["source"] in EVENTS))


def reconcile(labels, index, groups, answers, expected):
    mapped = {r["review_id"]: r for r in labels}
    require(len(labels) == len(mapped) and set(index) == set(mapped), "Review IDs changed")
    original, joined, spaces = [], {}, []
    for rid in sorted(index):
        r, link = mapped[rid], index[rid]
        j = link["source"]
        question = groups[link["group"]][link["kind"]]
        blank = dict(review_id=rid, query_a=question, query_b=groups[j]["seed"],
                     cached_answer=answers[j], label=None, answer_level_verdict=None, notes="")
        require(r["query_a"] == question and r["query_b"] == blank["query_b"], rid)
        if r["cached_answer"] != answers[j]:
            require(answers[j].replace("\u202f", " ") == r["cached_answer"], rid)
            spaces.append(rid)
        require(r["label"] in ("equivalent", "different")
                and r["answer_level_verdict"] in ("correct", "wrong", "insufficient"), rid)
        original.append(blank)
        joined[rid] = dict(**r, **link, recorded_answer=answers[j], event_detail=EVENTS.get(j))
    text = json.dumps(original, ensure_ascii=False, indent=2)
    require(any(hashlib.sha256(text.replace("\n", eol).encode()).hexdigest() == expected
                for eol in ("\n", "\r\n")), "Original review checksum mismatch")
    return joined, spaces


def snapshot(src, dest):
    # Include committed WAL records without opening the original database for writes.
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        copy = Path(tmp)/src.name
        for suffix in ("", "-wal"):
            p = Path(str(src)+suffix)
            if p.exists():
                shutil.copyfile(p, str(copy)+suffix)
        with closing(sqlite3.connect(copy)) as old, closing(sqlite3.connect(dest)) as new:
            old.backup(new)


def grade_arm(out, arm, joined, manifest, summary):
    folder = RAW/arm
    logs = [json.loads(line) for line in (folder/"decisions.jsonl").read_text().splitlines()]
    hits = {(r["group"], r["kind"], r["source"]): r for r in logs if r["hit"]}
    require(len(hits) == summary["results"][arm]["hits"], "Hit count changed")
    require(digest(folder/"cache.faiss") == summary["results"][arm]["index_sha256"], arm)
    chosen = set(sample(logs, manifest["sample_seed"]))
    graded = out/(arm+".db")
    snapshot(folder/"isolated.db", graded)
    primary, extras = [], []
    with closing(sqlite3.connect(graded)) as db:
        require(db.execute("SELECT count(*) FROM wrong_hit_labels").fetchone()[0] == 0, arm)
        require(db.execute("SELECT count(*) FROM request_logs WHERE route='cache'").fetchone()[0]
                == len(hits), arm)
        for rid, r in joined.items():
            key = r["group"], r["kind"], r["source"]
            require((arm in r["served_by"]) == (key in hits), rid)
            require((arm in r["sampled_for"]) == (key in chosen), rid)
            if key not in hits:
                continue
            hit = hits[key]
            require(hit["verdict"] == "SAFE" and hit["action"] == "serve", rid)
            ids = db.execute("""SELECT r.request_id FROM request_logs r JOIN cache_entries e
                ON r.served_entry_id=e.id WHERE r.route='cache' AND r.verifier_ran=1
                AND r.verifier_verdict='SAFE' AND r.query_text=? AND e.id=? AND e.query=? AND e.answer=?""",
                (r["query_a"], hit["entry"], r["query_b"], r["recorded_answer"])).fetchall()
            require(len(ids) == 1, rid)
            result = dict(**r, request_id=ids[0][0], entry_id=hit["entry"], similarity=hit["similarity"],
                          selected=key in chosen)
            (primary if key in chosen else extras).append(result)
        require(len(primary) == len({r["entry_id"] for r in primary}) == 300, arm)
        db.execute("CREATE TABLE review_sample(request_id TEXT PRIMARY KEY, review_id TEXT UNIQUE, selected INTEGER)")
        for batch in (primary, extras):
            with db:
                db.executemany("INSERT INTO review_sample VALUES(?,?,?)",
                    [(r["request_id"],r["review_id"],r["selected"]) for r in batch])
                db.executemany("""INSERT INTO wrong_hit_labels
                    (request_id,served_entry_id,pair_level_label,answer_level_verdict) VALUES(?,?,?,?)""",
                    [(r["request_id"], r["entry_id"], "equivalent" if r["label"]=="equivalent"
                      else "non_equivalent", r["answer_level_verdict"]) for r in batch])
            if batch is primary:
                with closing(TuningStore(str(graded))) as store:
                    require(store.reviewed_hits(0, 10000) == (300, metrics(primary)["answer_failure"]["errors"]),
                            "Tuner metric disagrees")
        require(db.execute("pragma integrity_check").fetchone() == ("ok",)
                and not db.execute("pragma foreign_key_check").fetchall(), "SQLite integrity")
    save(out/(arm+".json"), primary+extras)
    changed = [r for r in logs if r["kind"] == "changed"]
    diagnostics = [r for r in primary+extras if r["kind"] == "changed"]
    require(sum(r["hit"] for r in changed) == len(diagnostics), "Missing challenge review")
    return dict(sample=metrics(primary), all_labelled_hits=len(primary+extras),
                event_flags=[r["review_id"] for r in primary if r["event_detail"]],
                challenge_mismatches=rate(sum(r["label"]=="different" for r in diagnostics),len(changed)),
                challenge_ids=[r["review_id"] for r in diagnostics],
                observed_failures=Counter(r["answer_level_verdict"] for r in primary+extras))


def run(out, labels=LABELS):
    manifest = load(RAW/"manifest.json")
    groups = manifest["groups"]
    answers, entries = sources(RAW, groups)
    summary = load(RAW/"summary.json")
    joined, spaces = reconcile(load(labels), load(RAW/"review_index.json"), groups, answers,
                               summary["review_sha256"])
    out.mkdir(parents=True, exist_ok=False)
    grades = {a:grade_arm(out, a, joined, manifest, summary) for a in ARMS}
    invitations = [dict(source=i, query=g["seed"], answer=answers[i], unsupported_detail=EVENTS.get(i),
                        review_ids=[rid for rid,r in joined.items() if r["source"] == i])
                   for i,g in enumerate(groups) if "invitation" in g["seed"]]
    require(set(EVENTS) <= {r["source"] for r in invitations} <= set(entries), "Invitation mapping")
    save(out/"invitations.json", invitations)
    save(out/"review_flags.json", [r for r in joined.values() if r["label"]=="different"
                                   or r["answer_level_verdict"]!="correct" or r["event_detail"]])
    report = dict(labels_sha256=digest(labels), export_sha256=summary["review_sha256"],
                  spacing_only=spaces, reviews=len(joined), shared=sum(len(r["sampled_for"])==2
                  for r in joined.values()), pairs=Counter(r["label"] for r in joined.values()),
                  answers=Counter(r["answer_level_verdict"] for r in joined.values()), models=grades)
    save(out/"summary.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--labels", type=Path, default=LABELS)
    args = parser.parse_args()
    print(json.dumps(run(args.out, args.labels)["models"]))
