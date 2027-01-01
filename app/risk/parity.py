"""
Query parity guard: cheap, deterministic checks that a cached candidate answers the SAME question.

Why this exists
---------------
Embedding similarity cannot tell "X is Y?" from "X is NOT Y?" (they score 0.9+). The risk flags are read from the NEW
query only, and the verifier's mismatch check used to run only inside the VERIFY zone, so a SERVE-zone candidate
(similarity >= t_high) was returned with no check at all. A cached "No, ..." answer was served to the opposite question.

`candidate_conflict(new, cached)` compares the two query TEXTS, in every zone, and returns a short reason when they
differ in a number, a date, a negation, an opposite word, a named thing or the requested attribute.
The verifier uses the same function, so there is one definition of "these cannot be the same question".

All checks are pure regex/set logic: microseconds, no model, no network. Unit-tested in tests/test_parity_guard.py.
"""
from __future__ import annotations

import re

from app.risk.risk import NEGATION_PATTERN, NUMBER_PATTERN, TEMPORAL_PATTERN

_NEGATIONS = {"not", "n't", "cannot", "can't", "won't", "don't", "doesn't", "didn't", "isn't", "aren't", "wasn't",
              "weren't", "hasn't", "haven't", "hadn't", "wouldn't", "shouldn't", "couldn't"}

# One word of each pair in one query and the other word in the other query = a different question.
# Limit aliases to unambiguous terms observed in request logs.
ANTONYMS = (
    ("recover", "remove"), ("restore", "delete"),
    ("before", "after"), ("enable", "disable"), ("increase", "decrease"), ("add", "remove"), ("buy", "sell"),
    ("start", "stop"), ("open", "close"), ("true", "false"), ("valid", "invalid"), ("ascending", "descending"),
    ("maximum", "minimum"), ("max", "min"), ("include", "exclude"), ("allow", "deny"), ("higher", "lower"),
    ("largest", "smallest"), ("biggest", "smallest"), ("first", "last"), ("left", "right"), ("north", "south"),
    ("east", "west"), ("up", "down"), ("encrypt", "decrypt"), ("compress", "decompress"), ("import", "export"),
    ("push", "pull"), ("win", "lose"), ("always", "never"), ("all", "none"), ("same", "different"),
    ("older", "newer"), ("faster", "slower"), ("cheaper", "costlier"), ("pros", "cons"), ("advantages", "disadvantages"),
)

_WORD = re.compile(r"[A-Za-z][A-Za-z']*")

# Spelled-out numbers count as the same number as their digits ("five" == "5"). "one" is left out on purpose: it is
# mostly a pronoun ("which one"), not a quantity. Compounds ("twenty five") stay unequal to "25", which blocks and is safe.
_NUMBER_WORDS = {"zero": "0", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
                 "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
                 "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
                 "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70", "eighty": "80",
                 "ninety": "90", "hundred": "100", "thousand": "1000", "million": "1000000"}
_NUMBER_WORD = re.compile(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b", re.IGNORECASE)

# "latest", "most recent", "newest" and "last" (as in "my last commit") ask for the same thing.
_RECENCY = {"latest", "recent", "newest", "last"}
_RECENCY_IN_PATTERN = {"latest", "recent"}

# Map short forms and full names to the same entity.
_ALIASES = {"js": "javascript", "ts": "typescript", "py": "python", "k8s": "kubernetes", "postgres": "postgresql",
            "pg": "postgresql", "ml": "machinelearning", "ai": "artificialintelligence", "os": "operatingsystem"}


def _tokens(text: str) -> list[str]:
    """Words with a trailing possessive removed, so "France's" and "France" are the same word."""
    return [re.sub(r"(?:'s|')$", "", t) for t in _WORD.findall(text)]


_CODE_LIKE = re.compile(r"```|\S[ \t]*\r?\n[ \t]+\S")      # an indented line right after a non-blank line


def is_code_like(text: str) -> bool:
    """Multi-line text with indented lines, or a code fence: there, whitespace is part of the meaning."""
    return bool(_CODE_LIKE.search(text or ""))


_QUOTED = re.compile(
    r'"""(?:\\[\s\S]|(?!""")[^\\])*"""'
    r"|'''(?:\\[\s\S]|(?!''')[^\\])*'''"
    r'|"(?:\\[\s\S]|[^"\\])*"'
    r"|(?<!\w)'(?:\\[\s\S]|[^'\\])*'(?!\w)"
    r"|\x60[^\x60]*\x60"
)


def _collapse_outside_quotes(text: str) -> str:
    """Collapse whitespace everywhere EXCEPT inside quoted text, where it can be part of the value: len("a  b") != len("a b")."""
    out, pos = [], 0
    for m in _QUOTED.finditer(text):
        out.append(re.sub(r"\s+", " ", text[pos:m.start()]))
        out.append(m.group())
        pos = m.end()
    out.append(re.sub(r"\s+", " ", text[pos:]))
    return "".join(out).strip()


def normalize_query(text: str) -> str:
    """
    Trim and collapse whitespace so "delhi?\\n" and "delhi? " are the same query everywhere (embedding, logs, cache).
    Quoted contents are preserved, including escapes and multiline literals. Code-like
    text is retained verbatim: even trailing spaces or line endings can be string data.
    """
    text = text or ""
    if is_code_like(text):
        return text
    return _collapse_outside_quotes(text)


def _quoted_whitespace_differs(a: str, b: str) -> bool:
    """Same quoted strings once whitespace is collapsed, but not the same as written."""
    qa, qb = _QUOTED.findall(a), _QUOTED.findall(b)
    if not qa or len(qa) != len(qb):
        return False
    return qa != qb and [" ".join(q.split()) for q in qa] == [" ".join(q.split()) for q in qb]


_LETTER_CASE_TASK = re.compile(
    r"\b(?:upper[\s-]?case|lower[\s-]?case|capital\s+letter|letter|character|ascii|unicode)\b",
    re.IGNORECASE,
)
_PHRASE_MEANING = re.compile(r"\b(?:idiom|expression|meaning|means?|matlab)\b", re.IGNORECASE)
_LITERAL_CASE_TASK = re.compile(
    r"\b(?:string|literal|identifier|variable|filename|path|password|case|uppercase|lowercase|"
    r"print|output|return|exactly|verbatim|length|len|compare|equals?|regex|character|letter|ascii|unicode)\b"
    r"|\b\w+\s*\(",
    re.IGNORECASE,
)


def _case_sensitive_difference(a: str, b: str) -> bool:
    """Reject case changes in literal data, not ordinary sentence capitalization."""
    qa, qb = _QUOTED.findall(a), _QUOTED.findall(b)
    if len(qa) == len(qb):
        phrase_meaning = (_PHRASE_MEANING.search(a) and _PHRASE_MEANING.search(b)
                          and not _LITERAL_CASE_TASK.search(a) and not _LITERAL_CASE_TASK.search(b))
        for x, y in zip(qa, qb):
            if x != y and x.casefold() == y.casefold():
                # Capitalization inside a multiword idiom does not alter its
                # meaning. This exemption never applies to code or literal operations.
                if phrase_meaning and x[0] != "\x60" and len(x.split()) > 1:
                    continue
                return True
    if not (_LETTER_CASE_TASK.search(a) or _LETTER_CASE_TASK.search(b)):
        return False

    def letters(text: str) -> dict[str, set[str]]:
        forms: dict[str, set[str]] = {}
        for token in _tokens(text):
            if len(token) == 1:
                forms.setdefault(token.casefold(), set()).add(token)
        return forms

    first, second = letters(a), letters(b)
    return any(first[key] != second[key] for key in first.keys() & second.keys())


def _layout(text: str) -> list[str]:
    """The leading whitespace of every non-blank line."""
    return [ln[:len(ln) - len(ln.lstrip())] for ln in text.split("\n") if ln.strip()]


def _values(pattern: re.Pattern, text: str) -> list[str]:
    out = [m.group().strip().lower().replace(",", "") for m in pattern.finditer(text)]
    return ["not" if v in _NEGATIONS else v for v in out]


_K_SUFFIX = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s?k\b", re.IGNORECASE)
_ON_THE_HOUR = re.compile(r"\b(\d{1,2}):00\b")
_PRONOUN_FORMS = {"i", "i'm", "i've", "i'd", "i'll"}


def _normalise_amounts(text: str) -> str:
    """"$300k" -> "$300000" and "9:00" -> "9", so the same amount written two ways is one value."""
    text = _K_SUFFIX.sub(lambda m: str(int(round(float(m.group(1)) * 1000))), text)
    return _ON_THE_HOUR.sub(lambda m: m.group(1), text)


def _number_values(text: str) -> list[str]:
    """Digits and ordinals as written, plus spelled-out numbers as digits, in the order they appear."""
    text = _normalise_amounts(text)
    found = [(m.start(), m.group().strip().lower().replace(",", "")) for m in NUMBER_PATTERN.finditer(text)]
    found += [(m.start(), _NUMBER_WORDS[m.group().lower()]) for m in _NUMBER_WORD.finditer(text)]
    return [v for _, v in sorted(found)]


def _temporal_values(text: str) -> list[str]:
    """Dates and time words; the "latest / recent / last" family collapses to one marker so synonyms do not conflict."""
    values = [v for v in _values(TEMPORAL_PATTERN, _normalise_amounts(text)) if v not in _RECENCY_IN_PATTERN]
    if _words(text) & _RECENCY:
        values.append("recency")
    return values


# A number written next to a unit is one quantity: "4 days" is not "4 hours", even though both say 4.
_UNITS = {"second": "second", "sec": "second", "minute": "minute", "min": "minute", "hour": "hour", "hr": "hour", "day": "day",
          "week": "week", "month": "month", "year": "year", "yr": "year", "mm": "mm", "cm": "cm", "km": "km", "kilometre": "km",
          "kilometer": "km", "metre": "metre", "meter": "metre", "mile": "mile", "mi": "mile", "foot": "foot", "feet": "foot", "ft": "foot",
          "inch": "inch", "yard": "yard", "kg": "kg", "kilogram": "kg", "kilo": "kg", "gram": "gram", "g": "gram", "gm": "gram",
          "mg": "mg", "milligram": "mg", "microgram": "mcg", "mcg": "mcg", "m": "metre",
          "millimetre": "mm", "millimeter": "mm", "centimetre": "cm", "centimeter": "cm",
          "millilitre": "ml", "milliliter": "ml", "l": "litre", "pound": "pound", "lb": "pound", "ounce": "ounce",
          "saal": "year", "din": "day", "ghanta": "hour", "ghante": "hour", "mahine": "month",
          "oz": "ounce", "litre": "litre", "liter": "litre", "ml": "ml", "gallon": "gallon", "celsius": "celsius", "fahrenheit": "fahrenheit",
          "kelvin": "kelvin", "byte": "byte", "kb": "kb", "mb": "mb", "gb": "gb", "tb": "tb"}
_QUANTITY = re.compile(r"(\d+(?:\.\d+)?)\s?-?\s?([A-Za-z]+)")
_DIMENSIONS = re.compile(r"\b(\d+(?:\.\d+)?)[ -]by[ -](\d+(?:\.\d+)?)[ -]([a-z]+)\b", re.I)


def unit_name(word: str) -> str | None:
    word = word.lower()
    return _UNITS.get(word) or (_UNITS.get(word[:-1]) if len(word) > 2 and word.endswith("s") else None)


def _quantities(text: str) -> set[tuple[str, str]]:
    text = _normalise_amounts(text)
    text = _NUMBER_WORD.sub(lambda m: _NUMBER_WORDS[m.group().lower()], text)
    out = set()
    for num, unit in _QUANTITY.findall(text):
        if canonical := unit_name(unit):
            out.add((num, canonical))
    for length, width, unit in _DIMENSIONS.findall(text):
        if canonical := unit_name(unit):
            out.update(((length, canonical), (width, canonical)))
    return out


# A destination unit often has no adjacent number ("how many mg in a gram?").
_CONVERSION = re.compile(r"\b(?:convert|conversion|how many|kitn[aei]|kitney|equivalent|equals?)\b", re.I)
_UNIT_PAIR = re.compile(r"\b([a-z]+)\s+(?:to|into|in|mein|me)\s+([a-z]+)\b", re.I)
_REQUESTED_UNIT = re.compile(r"\b(?:how many|kitn[aei]|kitney)\s+([a-z]+)\b", re.I)


def _unit_conflict(a: str, b: str) -> bool:
    def units(text):
        return {u for word in _WORD.findall(text) if (u := unit_name(word))}

    def target(text):
        if request := _REQUESTED_UNIT.search(text):
            return unit_name(request[1])
        for left, right in _UNIT_PAIR.findall(text):
            if unit_name(left) and unit_name(right):
                return unit_name(right)
        return None

    x, y = units(a), units(b)
    if not x or not y:
        return False
    if x != y:
        return bool(x - y and y - x and (min(len(x), len(y)) >= 2 or
                                        (_CONVERSION.search(a) and _CONVERSION.search(b))))
    if len(x) == 2:
        first, second = target(a), target(b)
        return bool(first and second and first != second)
    return False


_QUESTION_WORDS = {
    "kab": "when", "kabb": "when", "kyun": "why", "kyu": "why", "kyon": "why", "kyoon": "why",
    "kahan": "where", "kahaan": "where", "kidhar": "where", "kaise": "how", "kaisa": "how",
    "kaisi": "how", "kya": "what", "kaun": "who", "kon": "who",
    "kitna": "quantity", "kitne": "quantity", "kitni": "quantity", "kitney": "quantity",
}


_CAPITAL = re.compile(r"\b(?:capital|ra[jz]dhani)\b|राजधानी")
_FORMER_CAPITAL = re.compile(
    r"\b(?:former|earlier|old|previous|original|erstwhile|first|puran[ai]|pehl[ei]) "
    r"(?:(?:state|national) )?(?:capital|ra[jz]dhani)\b|"
    r"\b(?:capital|ra[jz]dhani)\b.*\b(?:formerly|previously|pehle|thi)\b|"
    r"\bwhat (?:used to be|was) the capital\b|(?:पुरानी|पहली|पूर्व) राजधानी"
)
_SYNONYM = re.compile(r"\bsynonyms?\b")
_ANTONYM = re.compile(r"\b(?:antonyms?|opposite words?|opposite of)\b")


def _word_relation(text: str) -> str | None:
    """A request for both relations has no single direction."""
    synonym = bool(_SYNONYM.search(text))
    antonym = bool(_ANTONYM.search(text))
    if synonym == antonym:
        return None
    return "synonym" if synonym else "antonym"


# Compare explicit tasks in related families only. For example, a request
# to explain an acronym's use still asks about use, not its expansion.
_TASKS = {
    "sentence": re.compile(r"\b(?:in a sentence|sentence (?:with|using))\b"),
    "word": re.compile(r"\b(?:antonyms?|synonyms?|opposite word) (?:of|for)\b"),
    "example": re.compile(r"\bexamples? (?:of|for)\b|\b(?:give|show|provide|name) (?:me )?(?:an? )?example\b"),
    "input": re.compile(r"\b(?:input energy|energy input|energy .{0,64}?\b(?:takes? in|goes into|consumes?|receives?))\b"),
    "output": re.compile(r"\b(?:output energy|energy output|energy .{0,64}?\b(?:gives? out|comes out|produces?|releases?))\b"),
    "year": re.compile(r"\b(?:kaun|kon|kis)(?: se)? (?:saal|varsh)\b|\b(?:what|which) year\b"),
    "name": re.compile(r"\b(?:naam (?:kya|batao)|what (?:is|was) the name)\b"),
    "expansion": re.compile(r"\b(?:full (?:form|name|expansion)|stands? for|expand the acronym)\b"),
    "material": re.compile(r"\b(?:made (?:out )?(?:of|from)|composed of|what materials?|which materials?)\b"),
    "purpose": re.compile(r"\b(?:used for|uses? of|(?:purpose|function|job|role) of|kaam aat[ai]|kis kaam)\b"
                          r"|\bwhat (?:(?:job|role|function) )?(?:does|do) .+ (?:do|perform|play)\b"
                          r"|\buse .+ for\b|\bhow (?:is|are) .+ used\b|\bhow (?:to|(?:can|do) (?:i|we|you)) use\b"),
    "manufacture": re.compile(r"\b(?:manufactur(?:e|ed|ing)|assembl(?:e|ed|y)|how .+ (?:made|built))\b"),
    "operation": re.compile(r"\b(?:how .+ (?:works?|operates?)|working principle|principle of operation)\b"),
    "demonstration": re.compile(r"\b(?:demonstrate|show experimentally|experiment to show)\b"),
    "cause": re.compile(r"^(?:why |(?:can you |please )?explain why |what causes? )"),
    "symbol": re.compile(r"\b(?:symbol|abbreviation) (?:of|for) (?:the )?si unit\b"),
    "unit": re.compile(r"\bsi unit (?:of|for)\b"),
    "definition": re.compile(r"\b(?:what (?:is|are) (?!some\b|(?:the )?(?:types|kinds|forms) of\b)\w+"
                             r"|what (?:do|does) .+ mean|meaning of|definition of|define)\b"),
}
_TASK_FAMILIES = ({"expansion", "purpose", "material"}, {"demonstration", "cause"}, {"unit", "symbol"},
                  {"example", "definition"}, {"manufacture", "operation"}, {"input", "output"},
                  {"name", "year"}, {"word", "sentence"})


def _task(text: str) -> str | None:
    # Compound requests (e.g. "stand for and mean") are not just expansions.
    if "?" in text.rstrip("?!") or re.search(
        r"\b(?:and|or) (?:what|why|how|when|where|which|mean|cover|explain|describe|give|show)\b", text
    ):
        return None
    for name, pattern in _TASKS.items():
        if pattern.search(text):
            return name
    return None


def _task_conflict(a: str, b: str) -> bool:
    a, b = (" ".join(_QUOTED.sub(" ", s.casefold()).split()) for s in (a, b))
    # The requested relation matters even when both answers must be sentences.
    relation_a, relation_b = _word_relation(a), _word_relation(b)
    if relation_a and relation_b and relation_a != relation_b:
        return True
    if _CAPITAL.search(a) and _CAPITAL.search(b):
        if bool(_FORMER_CAPITAL.search(a)) != bool(_FORMER_CAPITAL.search(b)):
            return True
    left, right = _task(a), _task(b)
    return left != right and any(left in family and right in family for family in _TASK_FAMILIES)


def _intent_conflict(a: str, b: str) -> bool:
    """Compare a single explicit question word, ignoring quoted examples."""
    def intents(text):
        text = _QUOTED.sub(" ", text.casefold())
        # "Kya" may introduce a yes/no question. "Kaun sa" means which.
        text = re.sub(r"\b(?:kaun|kon)\s+(?:sa|si|se)\b", "kya", text)
        found = {_QUESTION_WORDS[w] for w in _WORD.findall(text) if w in _QUESTION_WORDS}
        if len(found) > 1:
            found.discard("what")
        return found

    left, right = intents(a), intents(b)
    return len(left) == len(right) == 1 and left != right


# A conflict requires both queries to name different members of the same family.
_EXCLUSIVE = [{"radius", "diameter", "circumference", "area", "perimeter", "volume"},
              {"commit", "push", "pull", "merge", "rebase", "stash", "checkout", "clone", "fetch"},
              {"recursion", "iteration"}, {"offer", "interview"}, {"celsius", "fahrenheit", "kelvin"},
              {"mean", "median", "mode"}, {"stack", "queue", "heap"}, {"tcp", "udp"}, {"inner", "outer", "cross"},
              {"string", "list", "dictionary", "tuple", "set"}, {"table", "chart"}]


def _exclusive_conflict(new_w: set[str], old_w: set[str]) -> bool:
    new_f, old_f = {_singular(w) for w in new_w}, {_singular(w) for w in old_w}
    for group in _EXCLUSIVE:
        a, b = new_f & group, old_f & group
        if a and b and a != b:
            return True
    return False


# Match the requested detail at the start of a question. A place mentioned
# later can simply qualify the subject ("the tallest mountain in Africa").
_PLACE = r"country|nation|city|state|province|continent"
_PLACE_REQUEST = re.compile(
    rf"^(?:in )?(?:what|which) ({_PLACE}) "
    r"(?:is|was|are|were|does|do|can|contains?|has|hosts?|houses?)\b"
)
_HEIGHT_REQUEST = re.compile(r"^(?:how (?:high|tall) (?:is|was)|what (?:is|was) the (?:height|elevation) of)\b")
_NAME_REQUEST = re.compile(r"^(?:name |what (?:is|was) (?:the )?name of )")
_PLACE_SUBJECT = re.compile(rf"^(?:what (?:is|was) )?(?:the )?(?:capital|{_PLACE})\b")
_LANDMARK = re.compile(
    r"^(?:what (?:is|was) |which )(?:the |\w+'s )?(?:tallest|highest|longest|largest|oldest) "
    r"(?:mountain|peak|building|tower|bridge|river|waterfall|monument|museum|lake|island)"
    r"(?: (?:in|on|of) .+)?$"
)


def _requested_attribute(text: str) -> str | None:
    """Identify explicit single requests. Leave ambiguous wording to the verifier."""
    text = " ".join(text.casefold().replace("’", "'").split()).rstrip("?.! ")
    if "?" in text or " and " in text or " or " in text:
        return None
    text = re.sub(r"^what's ", "what is ", text)
    if place := _PLACE_REQUEST.match(text):
        return "country" if place[1] == "nation" else place[1]
    if text.startswith(("where is ", "where was ", "where's ")):
        return "location"
    if _HEIGHT_REQUEST.match(text):
        return "height"
    if _NAME_REQUEST.match(text) or (text.startswith(("what is ", "what was ")) and text.endswith((" called", " named"))):
        # The name of a country can itself be the requested location.
        return None if _PLACE_SUBJECT.match(_NAME_REQUEST.sub("", text)) else "name"
    if _LANDMARK.match(text):
        return "name"
    return None


def _attribute_conflict(a: str, b: str) -> bool:
    first, second = _requested_attribute(a), _requested_attribute(b)
    if not first or not second or first == second:
        return False
    # "Where" leaves the requested geographic granularity unspecified.
    if "location" in (first, second):
        return first in ("name", "height") or second in ("name", "height")
    return True


_DIRECTION_WORDS = {"to", "from", "of", "into"}


def _directed_pairs(text: str) -> set[tuple[str, str]]:
    """(A, B) when a capitalised A comes before a capitalised B with "to / from / of / into" between them, close by:
    "Mumbai to Pune", "from Pune to Mumbai", "Is Delhi the capital of India". Order only matters when the words say it does,
    so "Celsius to Fahrenheit" against "Fahrenheit is how many Celsius" is left alone."""
    toks = [t for t in _tokens(text)]
    out = set()
    for i, a in enumerate(toks):
        if not a[0].isupper() or a.lower() in _PRONOUN_FORMS or (i == 0 and (len(toks) < 2 or toks[1].lower() not in _DIRECTION_WORDS)):
            continue
        for j in range(i + 1, min(i + 6, len(toks))):
            b = toks[j]
            if b[0].isupper() and b.lower() not in _PRONOUN_FORMS and any(t.lower() in _DIRECTION_WORDS for t in toks[i + 1:j]):
                out.add((_canonical(a.lower()), _canonical(b.lower())))
                break
    return out


def _canonical(word: str) -> str:
    return _ALIASES.get(word, word)


def _words(text: str) -> set[str]:
    return {_canonical(w.lower()) for w in _tokens(text)}


def _singular(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _proper_nouns(text: str) -> set[str]:
    """Capitalised words that are not the first word of the query (a rough, regex-only named-thing detector)."""
    tokens = [t for t in _tokens(text) if t.lower() not in _PRONOUN_FORMS]   # "I'm" is a pronoun, not a named thing
    names = {t.lower() for t in tokens[1:] if t[0].isupper() and not t.isupper()} | {t.lower() for t in tokens[1:] if len(t) > 1 and t.isupper()}
    return {_canonical(n) for n in names}


_INTEGER = r"(?:0|[1-9][0-9]*)"
_BINARY = re.compile(
    rf"what is ({_INTEGER}) (plus|minus|times|divided by|\+|-|\*|/) ({_INTEGER})\??",
    re.ASCII | re.IGNORECASE,
)
_NAMED = re.compile(
    rf"what is the (sum|product|difference|quotient) of ({_INTEGER}) and ({_INTEGER})\??",
    re.ASCII | re.IGNORECASE,
)
_OPERATORS = {"sum": "plus", "+": "plus", "product": "times", "*": "times",
              "difference": "minus", "-": "minus", "quotient": "divided by", "/": "divided by"}


def integer_operation(text: str) -> tuple[str, str, str] | None:
    """Only standalone, two-operand questions. Keep literal operands in order."""
    if match := _BINARY.fullmatch(text):
        left, op, right = match.groups()
    elif match := _NAMED.fullmatch(text):
        op, left, right = match.groups()
    else:
        return None
    op = op.lower()
    return _OPERATORS.get(op, op), left, right


def candidate_conflict(new_query: str, cached_query: str) -> str | None:
    """Return a reason ("number_mismatch", ...) when the two queries cannot share an answer, else None."""
    if (is_code_like(new_query) or is_code_like(cached_query)) and _layout(new_query) != _layout(cached_query):
        return "layout_mismatch"          # same words, different indentation / line structure: not the same program
    if _quoted_whitespace_differs(new_query, cached_query):
        return "quoted_whitespace_mismatch"   # len("a  b") vs len("a b"): the quoted value itself differs
    if _case_sensitive_difference(new_query, cached_query):
        return "case_mismatch"
    if _number_values(new_query) != _number_values(cached_query):
        return "number_mismatch"
    new_op, old_op = integer_operation(new_query), integer_operation(cached_query)
    if new_op and old_op and new_op[0] != old_op[0]:
        return "operation_mismatch"
    qa, qb = _quantities(new_query), _quantities(cached_query)
    if (qa and qb and qa != qb) or _unit_conflict(new_query, cached_query):
        return "unit_mismatch"
    if _intent_conflict(new_query, cached_query) or _task_conflict(new_query, cached_query):
        return "intent_mismatch"
    if _temporal_values(new_query) != _temporal_values(cached_query):
        return "temporal_mismatch"
    if _values(NEGATION_PATTERN, new_query) != _values(NEGATION_PATTERN, cached_query):
        return "negation_mismatch"
    new_w, old_w = _words(new_query), _words(cached_query)
    if qa and qb and {"lowest", "highest"} <= new_w & old_w:
        if (new_query.lower().index("lowest") < new_query.lower().index("highest")) != (
                cached_query.lower().index("lowest") < cached_query.lower().index("highest")):
            return "term_mismatch"
    for a, b in ANTONYMS:
        if (a in new_w and b in old_w and a not in old_w and b not in new_w) or \
           (b in new_w and a in old_w and b not in old_w and a not in new_w):
            return "antonym_mismatch"
    if _exclusive_conflict(new_w, old_w):
        return "term_mismatch"
    # A named thing in one query that the other does not mention at all ("France" vs "Germany").
    new_forms, old_forms = {_singular(w) for w in new_w}, {_singular(w) for w in old_w}
    if {n for n in _proper_nouns(cached_query) if _singular(n) not in new_forms} or \
       {n for n in _proper_nouns(new_query) if _singular(n) not in old_forms}:
        return "entity_mismatch"
    pa, pb = _directed_pairs(new_query), _directed_pairs(cached_query)
    if any((y, x) in pb for x, y in pa if x != y):
        return "entity_order_mismatch"
    if new_query != cached_query and _attribute_conflict(new_query, cached_query):
        return "attribute_mismatch"
    return None
