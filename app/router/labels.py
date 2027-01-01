"""Pure helpers for robust, order-invariant router label generation."""

import re

LABEL_VERSION = 4          # bump when the judge prompt or the label rule changes; older rows are then not mixed in
MAX_VERDICT_CHARS = 40     # the judge is told to reply with ONE token; a long reply is explanation, and may contradict its own verdict

# Both models get this system message when labels are generated. Long open-ended answers otherwise hit the output cap and are
# discarded, which throws away exactly the hard queries the router needs. The judge then compares equal-length answers.
ANSWER_STYLE_PROMPT = "Answer the question accurately and completely, but concisely: at most about 350 words, with no preamble."

JUDGE_PROMPT = """You are checking whether a SMALL language model answered as well as a LARGE one.

QUESTION: {question}

ANSWER A: {answer_a}

ANSWER B: {answer_b}

Judge each answer only on whether it is correct, complete and sufficient for the question as asked.
Do NOT prefer an answer because it is longer, more detailed, better formatted or adds extra background.
If both answers are correct and sufficient, reply TIE.
Reply with exactly one token and nothing else: A, B or TIE."""


def parse_verdict(response: str) -> str | None:
    """Extract one unambiguous A/B/TIE verdict from a SHORT judge reply; a long reply (explanation) is rejected."""
    if response is None or len(response.strip()) > MAX_VERDICT_CHARS:
        return None
    tokens = re.findall(r"\b(?:A|B|TIE)\b", response.upper())
    return tokens[0] if len(set(tokens)) == 1 else None


def resolve_label(first: str | None, second: str | None) -> int | None:
    """
    Combine the two judge orders into 0 = small is sufficient, 1 = large needed, None = unusable.
    first: A = small, B = large.  second: A = large, B = small.

        large wins both orders (B, A)                      -> 1   the only evidence that the small answer was worse
        small wins both (A, B) / tie both / tie+small win  -> 0
        the verdict follows the POSITION (A, A) or (B, B)  -> 0   the judge cannot tell them apart, so the small one is enough
        large ahead in one order and tied in the other     -> 1   leans large and never leans small (mirror of "small ahead + tie" -> 0)
        anything else, or a judge reply that could not be read -> None (the script saves these, with the raw replies, for you to read)
    """
    if first is None or second is None:
        return None
    if (first, second) in (("B", "A"), ("B", "TIE"), ("TIE", "A")):
        return 1
    if (first, second) in (("A", "B"), ("TIE", "TIE"), ("A", "A"), ("B", "B"), ("A", "TIE"), ("TIE", "B")):
        return 0
    return None


def is_position_biased(first: str | None, second: str | None) -> bool:
    """True when the judge picked the same POSITION in both orders (A,A or B,B), i.e. it followed order, not quality."""
    return (first, second) in (("A", "A"), ("B", "B"))


def merge_results(existing: list[dict], new: list[dict]) -> list[dict]:
    """Union by query text; rows from an older judge prompt/label rule (different label_version) are dropped, new rows win."""
    kept = {r["query"]: r for r in existing if r.get("label_version") == LABEL_VERSION}
    for r in new:
        kept[r["query"]] = r
    return list(kept.values())


MIN_PER_CLASS = 10   # fewer than this and a held-out score is noise (the trainer itself refuses fewer than 3 in the training part)


def trainable(n_small: int, n_large: int, min_per_class: int = MIN_PER_CLASS) -> tuple[bool, str]:
    """Whether there are enough labels of BOTH kinds to train a router, and a plain-language reason when there are not."""
    short = [(name, n) for name, n in (("small is enough", n_small), ("large needed", n_large)) if n < min_per_class]
    if not short:
        return True, ""
    kind, n = min(short, key=lambda s: s[1])
    return False, (f"Not enough labels to train: only {n} labelled '{kind}' (need at least {min_per_class} of each kind). "
                   f"Your {n_small + n_large} labels are {n_small} small-is-enough and {n_large} large-needed. "
                   f"Nothing was trained and the existing router file was not touched. Add queries that the small model "
                   f"is likely to get wrong (hard reasoning, long multi-part tasks), and run the script again; labels accumulate.")


def unresolved_reason(first: str | None, second: str | None) -> str:
    """Why resolve_label returned None, in words, for the file of skipped queries."""
    if first is None or second is None:
        return "judge reply was not a single A, B or TIE (empty, too long, or contradictory), so no verdict could be read"
    return f"verdicts could not be combined (first order {first}, second order {second})"


def split_position_biased(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """(clean, biased): rows whose two judge verdicts followed the position are separated out. No API calls needed."""
    clean, biased = [], []
    for r in rows:
        (biased if is_position_biased(r.get("judge_v1"), r.get("judge_v2")) else clean).append(r)
    return clean, biased


def should_save_logistic_router(configured_model: str, gate_ok: bool) -> tuple[bool, str]:
    """generate_router_labels.py trains a 7-feature logistic router. It may only write config.router.model_path
    when that is the router type the server is configured to load; otherwise it would replace a working embedding router."""
    if configured_model != "logistic_regression":
        return False, (f"router.model is '{configured_model}', not 'logistic_regression', so the 7-feature model was NOT saved "
                       f"(it would overwrite your working router file). Train with scripts/train_embedding_router.py instead.")
    if not gate_ok:
        return False, "held-out gate failed"
    return True, ""
