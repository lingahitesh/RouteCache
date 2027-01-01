"""Local checks on the source answer, independent of query equivalence.

An unknown fact gets no assurance from these checks. Only scoped, reviewed
references and calculations with an unambiguous numeric result are tested.
"""
import re
import unicodedata
from math import gcd, lcm, isqrt
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction

from app.risk.parity import integer_operation, unit_name
from app.cache.models import CacheCandidate
from app.cache.language import language_mismatch
from app.risk.risk import ENTITY_PATTERN, NUMBER_PATTERN, NEGATION_PATTERN, COMPARISON_PATTERN


@dataclass(frozen=True)
class Admission:
    level: str
    rejection: str | None = None
    ttl_cap: int | None = None
    min_similarity: float = 0.
    requires_review: bool = False


_LOW = Admission("low")
_MEDIUM = Admission("medium", ttl_cap=86400, min_similarity=.90)
_REVIEW = Admission("high", ttl_cap=86400, min_similarity=.90, requires_review=True)
_CHECKED = Admission("calculation")
_SENSITIVE = re.compile(
    r"\b(?:medic(?:al|ine|ation)s?|symptoms?|diagnos\w*|treatments?|dos(?:e|age)s?|prescri\w*|"
    r"insulin|pregnan\w*|allerg\w*|antibiotics?|emergency|first aid|legal(?! (?:balls|deliveries|moves))|lawyer|lawsuit|"
    r"regulations?|visa|tax(?:es|ation)?|invest(?:ing|ments?|or)?|stocks?|mortgage|interest rate|"
    r"financial|trading|crypto(?:currency)?|blood pressure|chest pain|heart attack|"
    r"ibuprofen|paracetamol|aspirin|cancer|depression|suicid\w*|poison\w*|"
    r"bank account|account balance|passwords?|api keys?|private keys?|otp|dawai|ilaaj)\b"
)
_VOLATILE = re.compile(
    r"\b(?:today|tomorrow|yesterday|now|current(?:ly)?(?! working directory)|latest|recent|live|upcoming|"
    r"weather|forecast|news|exchange rate|price|prices|availability|in stock|"
    r"(?:last|next|this) (?:week|month|year)|aaj|abhi|mausam|filhaal|taaza)\b"
)
_FACT = re.compile(r"\b(?:who|where|when|which|how many|what (?:city|country|state|year|date)|"
                   r"capital of|kab|kahan|kahaan|kaun|kis|kitn[aei])\b")
_EXPLANATION = re.compile(
    r"\b(?:what|"
    r"how (?:do|does|is|are|can|to)|why|kyun?|kyon|kaise|kya|meaning of|known for|famous for|"
    r"(?:role|function|job|purpose|author|director|difference) (?:of|between)|"
    r"(?:practical|useful|simple) tip|tip for|examples? of)\b|"
    r"^(?:name|identify|is it possible|explain how|describe how|define|give the definition of)\b"
)


def _incomplete(question: str, response: str) -> bool:
    """Catch unfinished prose and circular definitions without imposing a length minimum."""
    if re.fullmatch(r"(?:n/a|tbd|unknown|not (?:known|available)|\[.*?here\])\.?", response):
        return True
    if response.endswith(("...", "…")) or response.count("\x60\x60\x60") % 2:
        return True
    plain = response.strip(" .?!*")
    if plain == question and (_FACT.search(question) or _EXPLANATION.search(question)):
        return True
    definition = re.fullmatch(r"(?:what (?:is|are)|define|explain|what does) (.+?)(?: mean)?", question)
    if definition:
        subject = re.sub(r"^(?:an?|the) ", "", definition[1])
        if re.fullmatch(rf"(?:(?:an? |the )?{re.escape(subject)} (?:is|are|means) )?"
                        rf"(?:an? |the )?(?:(?:type|kind|form) of )?{re.escape(subject)}", plain):
            return True
    if re.search(r"\b(?:what|which) unit\b", question) and plain.endswith((" size", " length", " weight")):
        return set(plain.split()) <= set(question.split())
    return False


@dataclass(frozen=True)
class Reference:
    topic: str
    request: str
    expected: str
    contradictory: str = ""

    def matches(self, question: str) -> bool:
        return bool(re.search(self.topic, question) and re.search(self.request, question))

    def rejects_answer(self, answer: str) -> bool:
        return not re.search(self.expected, answer) or bool(re.search(
            r"\b(?:no|not|never|isn't|cannot|can't|nahi[n]?)\b|नहीं", answer
        )) or bool(
            self.contradictory and re.search(self.contradictory, answer)
        )


_AUTHOR = r"\b(?:author(?:ed)?|wrote|written by|writer)\b"
_DIRECTOR = r"\b(?:director|directed|direct)\b"
_INGREDIENT = r"\b(?:(?:main|primary|mukhya|chief|key) ingredients?|made (?:of|from)|kis se|kisse)\b"
_STATE = r"\b(?:state|rajya|pradesh)\b"

# Reviewed facts are scoped by both subject and requested property. Keep the
# original response for the caller and logs even when it cannot be reused.
_REFERENCES = (
    Reference(r"\bnational science day\b", r"\b(?:date|kab|when|tareekh)\b",
              r"\b(?:28(?:th)?[ ./-]+(?:feb(?:ruary)?|0?2|फरवरी)|feb(?:ruary)?[ .-]+28(?:th)?)\b"),
    Reference(r"\bhornbill festival\b", r"\b(?:state|rajya)\b", r"\bnagaland\b|नागालैंड"),
    Reference(r"\b(?:srinagar.*dras|dras.*srinagar)\b", r"\b(?:which|what|name the) (?:mountain )?pass\b",
              r"\bzoji[ -]?la\b"),
    Reference(r"\blitti\b", r"\b(?:stuffing|filling|stuffed|bharte)\b",
              r"\b(?:sattu|chana|gram flour)\b|सत्तू|चना", r"\bwheat\b|गेह[ूु]"),
    Reference(r"\borchestra\b", r"\b(?:instrument|plays?|sounds?)\b.*\b(?:tun\w*|note a)\b",
              r"\boboe\b"),
    Reference(r"\bloktak\b", r"\bfloating (?:islands?|masses)\b.*\bcalled\b|\b(?:name|term)\b.*\bfloating\b",
              r"\bphumdis?\b"),
    Reference(r"\b(?:dahi|curd|yogh?urt)\b", r"\b(?:mak+khan|butter)\b.*\bban(?:a|ta|ti)?\b|"
              r"\b(?:make|churn|get)\b.*\bbutter\b|\bbutter be made\b",
              r"\b(?:yes|haan?|ban sakta|bana sakte|churn\w*|math\w*|manth\w*|butter can be made)\b|हाँ|हां|मथ"),
    Reference(r"\b(?:chak de[! ]+india)\b", _DIRECTOR, r"\bshimit amin\b", r"\bsantoshi\b"),
    Reference(r"\b(?:dilwale dulhania le jayenge|ddlj)\b", _DIRECTOR, r"\baditya chopra\b", r"\bkaran johar\b"),
    Reference(r"\bgrand trunk road\b", r"\b(?:sixteenth|16th) century\b.*\b(?:built|commissioned|ruler)\b|"
              r"\b(?:built|commissioned|ruler)\b.*\b(?:sixteenth|16th) century\b",
              r"\bsher shah suri\b", r"\bakbar\b"),
    Reference(r"\bdhokla\b", _INGREDIENT, r"\b(?:besan|(?:gram|chickpea) flour|rice.*(?:dal|lentil\w*)|"
              r"(?:dal|lentil\w*).*rice)\b|बेसन", r"\bmaida\b|मैदा"),
    Reference(r"\bshadow lines\b", _AUTHOR, r"\bamitav ghosh\b", r"\btagore\b"),
    Reference(r"\bblue umbrella\b", _AUTHOR, r"\bruskin bond\b", r"\bwilliam steig\b"),
    Reference(r"^(?!.*\b(?:former|old|previous|puran[ai])\b).*\b(?:odisha|orissa)\b",
              r"\b(?:capital|rajdhani)\b", r"\bbhubaneswar\b|भुवनेश्वर"),
    Reference(r"\bdhuan?dhar falls\b", _STATE, r"\bmadhya pradesh\b|मध्य प्रदेश", r"\brajasthan\b"),
    Reference(r"\borange river\b", r"\b(?:mouth|empt\w* into|flow\w* into the sea)\b",
              r"\b(?:alexander bay|oranjemund)\b", r"\bagulhas\b"),
    Reference(r"\bpatwon? ki haveli\b", r"\b(?:city|town|shahar|shehar)\b",
              r"\bjaisalmer\b|जैसलमेर", r"\bjodhpur\b"),
    Reference(r"\bgond (?:ke )?ladd?[ou]o?\b", _INGREDIENT,
              r"\bedible gum\b|^gond(?:[., (]|$)|(?:ingredient is|is made from) gond\b|गोंद",
              r"\b(?:peanut|groundnut)\b|मूंगफली"),
    Reference(r"\bnati dance\b", _STATE, r"\bhimachal pradesh\b|हिमाचल प्रदेश", r"\buttarakhand\b"),
    Reference(r"\btehri dam\b", r"\briver\b", r"\bbhagirathi\b|भागीरथी"),
    # A definition that just repeats "offside position" omits the positional condition.
    Reference(r"\boffside\b.*\b(?:football|soccer)\b|\b(?:football|soccer)\b.*\boffside\b",
              r"\b(?:mean|meaning|define|definition|what is|explain)\b",
              r"\b(?:second[- ](?:to[- ])?last|second[- ]furthest|two opponents|two defenders)\b"),
    Reference(r"\bemperor penguin[s]?\b", r"\b(?:eat|diet|food|feed)\b",
              r"\b(?:fish|silverfish)\b", r"\bfish[, ]+(?:such as|especially|including|like) (?:antarctic )?krill\b"),
)

_UNCERTAIN = re.compile(
    r"^(?:sorry[, ]+|i(?:'m| am) sorry[, ]+)?(?:i (?:do not|don't) know\b|i(?:'m| am) (?:not sure|unsure)\b|"
    r"i (?:cannot|can't) (?:verify|confirm|determine|answer)\b|mujhe (?:nahi pata|pata nahi)\b)"
)

_NUMBER = re.compile(r"(?:the answer is\s+)?([-+]?\d{1,30}(?:\.\d{1,20}|/\d{1,30})?)\.?")
_PERCENT = re.compile(r"(?:what is |find |calculate )?(\d{1,12})\s*(?:percent|%) of (\d{1,12})\??")
_MATH = re.compile(
    r"\d\s*(?:[+\-*/^×÷=]|plus\b|minus\b|times\b|divided by\b|percent\b|%)|"
    r"\b(?:solve|calculate|compute|evaluate|simplify|integrate|differentiate|"
    r"sum of|product of|factorial|square root|cube root|sqrt|equation|logarithm|"
    r"convert|perimeter|area of|median of|average speed|probability of|chance of|"
    r"multiple of|common (?:divisor|factor)|prime number|diagonals|angles|"
    r"how much|elapsed?|combined|in total|how many remain|subtract|multiply|divide|gcd|lcm|"
    r"plus|minus|multiplied by|divided by|squared|cubed|median|average|fraction)\b|"
    r"\d+\s*[a-z]?\s*=|"
    r"\b\d.{0,128}\b(?:cost|costs|per|each|how many|how far|how fast|how old|total|remain|left)\b|"
    r"\b(?:how many|kitn[aei])\s+(?:minutes?|seconds?|days?|hours?|metres?|meters?|tiles?)\b"
)
_BINARY = re.compile(r"(?:(?:calculate|compute|what is) )?(\d{1,30})\s*([+\-*/×÷])\s*(\d{1,30})\??")

# Each multiplier is expressed in the smallest supported unit of its family.
_SCALE = {
    "kg": ("mass", 1_000_000), "gram": ("mass", 1000), "mg": ("mass", 1),
    "km": ("length", 1_000_000), "metre": ("length", 1000), "cm": ("length", 10), "mm": ("length", 1),
    "litre": ("volume", 1000), "ml": ("volume", 1),
    "day": ("time", 86400), "hour": ("time", 3600), "minute": ("time", 60), "second": ("time", 1),
}
_AMOUNT = r"(?:\d{1,12}(?:\.\d{1,9})?|one|an?|ek)"
_FORWARD = re.compile(
    rf"(?:(?:convert|express|what is) )?({_AMOUNT})\s*([a-z]+) (?:to|in|into|mein kitn[aei]) "
    r"([a-z]+)(?: hote? (?:hain|hai))?\??"
)
_REVERSE = re.compile(
    rf"how many ([a-z]+) (?:(?:are |are there )?in|is|does) ({_AMOUNT})\s*([a-z]+)(?: equal(?: to)?)?\??"
)
_MEASURED = re.compile(r"([-+]?\d{1,25}(?:\.\d{1,15})?)\s*([a-z]+)?\.?")


def _conversion(question: str, response: str) -> Admission | None:
    if re.search(r"\b(?:paun[ae]|aadh[ae]|dedh)\b", question) and "ghant" in question and "minut" in question:
        if re.search(r"\d", question):
            return Admission("calculation", "unsupported_calculation")
        minutes = 90 if "dedh" in question else 30 if "aadh" in question else 45
        if re.fullmatch(rf"{minutes}\s*(?:minutes?|mins?|मिनट)?\.?", response):
            return _CHECKED
        return Admission("calculation", "calculation_mismatch")
    if match := _FORWARD.fullmatch(question):
        amount, original, requested = match.groups()
    elif match := _REVERSE.fullmatch(question):
        requested, amount, original = match.groups()
    else:
        return None
    src, dst = unit_name(original), unit_name(requested)
    if not src and not dst:
        return None
    if src not in _SCALE or dst not in _SCALE or _SCALE[src][0] != _SCALE[dst][0]:
        return Admission("calculation", "unsupported_calculation")
    expected = Fraction(amount if amount[0].isdigit() else 1) * _SCALE[src][1] / _SCALE[dst][1]
    prefix = f"{amount} {original} mein "
    if response.startswith(prefix) and response.endswith((" hote hain.", " hote hain")):
        response = response[len(prefix):].removesuffix(".").removesuffix(" hote hain")
    result = _MEASURED.fullmatch(response)
    if result and (not result[2] or unit_name(result[2]) == dst) and Fraction(result[1]) == expected:
        return _CHECKED
    return Admission("calculation", "calculation_mismatch")


def _calculation(query: str) -> Fraction | None:
    """Use exact rational arithmetic for the supported grammar, never evaluate input."""
    if match := re.fullmatch(r"(?:what is |find )?(?:the )?(gcd|greatest common (?:factor|divisor)|"
                             r"lcm|least common multiple) (?:of )?(\d{1,15}) (?:and|&) (\d{1,15})", query):
        function = gcd if match[1].startswith("g") else lcm
        return Fraction(function(int(match[2]), int(match[3])))
    if match := re.fullmatch(r"(?:what is |find )?(?:the )?(square|cube) root of (\d{1,15})", query):
        n = int(match[2])
        power = 2 if match[1] == "square" else 3
        value = isqrt(n) if power == 2 else round(n ** (1/3))
        return Fraction(value) if value ** power == n else None
    if match := re.fullmatch(r"(?:what is |find |simplify )?(?:the )?(?:simplest form of the )?"
                             r"fraction (\d{1,15})/(\d{1,15})(?: in simplest form)?", query):
        a, b = int(match[1]), int(match[2])
        return Fraction(a, b) if b else None
    if match := _PERCENT.fullmatch(query):
        return Fraction(int(match[1]) * int(match[2]), 100)
    if match := _BINARY.fullmatch(query):
        op = {"+": "plus", "-": "minus", "*": "times", "×": "times",
              "/": "divided by", "÷": "divided by"}[match[2]]
        return _binary_result(op, int(match[1]), int(match[3]))
    calculation = integer_operation(query)
    if not calculation:
        return None
    op, first, second = calculation
    if max(len(first), len(second)) > 30:
        return None
    return _binary_result(op, int(first), int(second))


def _binary_result(op: str, a: int, b: int) -> Fraction | None:
    if op == "divided by":
        return Fraction(a, b) if b else None
    return Fraction({"plus": a + b, "minus": a - b, "times": a * b}[op])


def assess(query: str, answer: str, system_prompt: str | None = None) -> Admission:
    """Local admission policy. Reject unsupported calculations and volatile facts."""
    if not answer.strip():
        return Admission("invalid", "empty_answer")
    question = " ".join(unicodedata.normalize("NFKC", query).casefold().split()).rstrip("?.")
    response = " ".join(unicodedata.normalize("NFKC", answer).casefold().replace("’", "'").split())
    if language_mismatch(question, response, system_prompt):
        return Admission("invalid", "language_mismatch")
    if _UNCERTAIN.search(response):
        return Admission("invalid", "uncertain_answer")
    if _SENSITIVE.search(question) or _SENSITIVE.search(response):
        return Admission("high", "sensitive_fact")
    if _VOLATILE.search(question) or _VOLATILE.search(response):
        return Admission("temporal", "time_sensitive")
    references = [ref for ref in _REFERENCES if ref.matches(question)]
    if any(ref.rejects_answer(response) for ref in references):
        return Admission("invalid", "reference_mismatch")
    if conversion := _conversion(question, response):
        return conversion
    expected = _calculation(question)
    if expected is not None:
        match = _NUMBER.fullmatch(response)
        try:
            if match and Fraction(match[1]) == expected:
                return _CHECKED
        except (ZeroDivisionError, ValueError):
            pass
        return Admission("calculation", "calculation_mismatch")
    units = {unit_name(w) for w in re.findall("[a-z]+", question)}
    if _MATH.search(question) or len(units.intersection(_SCALE)) >= 2:
        return Admission("calculation", "unsupported_calculation")
    if _incomplete(question, response):
        return Admission("invalid", "incomplete_answer")
    if references:
        return _MEDIUM
    if _FACT.search(question) or _EXPLANATION.search(question):
        return _REVIEW
    if (ENTITY_PATTERN.search(query) or NUMBER_PATTERN.search(query)
            or NEGATION_PATTERN.search(query) or COMPARISON_PATTERN.search(query)):
        return _MEDIUM
    return _LOW


def reuse_issue(query: str, candidate: CacheCandidate, system_prompt: str | None = None) -> str | None:
    """Apply the stricter of the source and incoming requirements, including legacy rows."""
    if candidate.source_rejected:
        return "reviewed_wrong"
    source = assess(candidate.query, candidate.answer, system_prompt)
    incoming = source if query == candidate.query else assess(query, candidate.answer, system_prompt)
    for policy in (source, incoming):
        if policy.rejection:
            return policy.rejection
        if policy.ttl_cap is not None:
            age = datetime.now(timezone.utc) - candidate.provenance.created_at
            if age.total_seconds() >= policy.ttl_cap:
                return "source_expired"
        if candidate.similarity < policy.min_similarity:
            return "source_similarity"
        if policy.requires_review and not candidate.provenance.source_verified:
            return "source_unverified"
    return None
