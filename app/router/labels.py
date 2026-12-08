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
        large ahead in one order and tied in the other     -> None (ambiguous: neither clearly needed nor clearly not)
    """
    if first is None or second is None:
        return None
    if (first, second) == ("B", "A"):
        return 1
    if (first, second) in (("A", "B"), ("TIE", "TIE"), ("A", "A"), ("B", "B"), ("A", "TIE"), ("TIE", "B")):
        return 0
    return None


def merge_results(existing: list[dict], new: list[dict]) -> list[dict]:
    """Union by query text; rows from an older judge prompt/label rule (different label_version) are dropped, new rows win."""
    kept = {r["query"]: r for r in existing if r.get("label_version") == LABEL_VERSION}
    for r in new:
        kept[r["query"]] = r
    return list(kept.values())
