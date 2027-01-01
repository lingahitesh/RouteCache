"""Conservative local language checks for cacheable prose.

Use multiple function words as evidence. Short names, numbers and code are
often language-neutral, so an unknown language alone never triggers rejection.
"""
import re

_OUTPUT = re.compile(
    r"\b(?:answer|respond|reply|write|explain|translate|output|return|say)(?: only)? "
    r"(?:in|into|using) (?:plain |simple )?(english|german|french|spanish|italian|hindi|hinglish)\b"
    r"|\b(?:in|into) (english|german|french|spanish|italian|hindi|hinglish)$"
)
_TRANSLATION = re.compile(r"\b(?:translat\w*|how do you say|how to say|ko .+ mein)\b")
_ENGLISH = re.compile(r"\b(?:what|who|when|where|which|how|why|does|can|explain|give|describe|define|tell)\b"
                      r"|^(?:is|are|do|did|could|would|should|name|show)\b")
_HINGLISH = re.compile(r"\b(?:kya|hai|hain|kaise|kyun|kaun|kitn[iae]|batao|kahan|kab)\b")
_MARKERS = {
    "german": "ein eine einer eines der die das den dem ist sind wird werden und oder um zu mit im für "
              "auf sich nicht können haben hat zum zur zwei dieselben durch",
    "spanish": "el la los las una un es se para que por con del de como son puede usa utiliza",
    "french": "le la les une un des est sont pour qui que avec dans peut permet sert aux du de",
    "italian": "il lo gli una un sono per che con della delle viene può serve usato",
    "english": "the is are for used with can by which that uses and to from",
}
_WORDS = {key: set(value.split()) for key, value in _MARKERS.items()}
_CODE = re.compile(r"\x60{3}.*?\x60{3}|\x60[^\x60]+\x60|https?://\S+", re.S)
_OTHER_SCRIPT = re.compile(r"[\u0400-\u052f\u0600-\u06ff\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]")
_GERMAN_PHRASE = re.compile(
    r"\b(?:ist (?:eine?|der|die|das)|wird (?:für|zum)|sind die|"
    r"(?:elektrische|mechanische|chemische|thermische|kinetische|potenzielle) energie)\b"
    r"|^(?:ja|nein)(?:[.!]?$|[,.!]\s+(?:eine?|das|die|der|es|man|sie|er)\b)"
)
_SHORT_PHRASES = {
    "french": re.compile(r"^(?:oui[.!]?$|(?:oui, )?c['’]est (?:une?|la|le)\b|énergie électrique\b)"),
    "spanish": re.compile(r"^(?:sí[.!]?$|(?:sí, )?es (?:un|una|la|el)\b|energía eléctrica\b)"),
    "italian": re.compile(r"^(?:sì[.!]?$|(?:sì, )?è (?:un|una|la|il)\b|energia elettrica\b)"),
}


def _prose_language(text: str) -> str | None:
    text = _CODE.sub(" ", text)
    if _GERMAN_PHRASE.search(text):
        return "german"
    for language, phrase in _SHORT_PHRASES.items():
        if phrase.search(text.strip()):
            return language
    other = len(_OTHER_SCRIPT.findall(text))
    if other >= 3 and other * 2 > len(text):
        return "other"
    devanagari = len(re.findall(r"[\u0900-\u097f]", text))
    if devanagari >= 3 and not re.search(r"[a-z0-9]", text):
        return "hindi"
    if devanagari >= 12 and len(text.split()) >= 4:
        return "hindi"
    words = re.findall(r"[^\W\d_]+", text)
    if len(words) < 4:
        return None
    vocab = set(words)
    scores = sorted((len(vocab & markers), name) for name, markers in _WORDS.items())
    best, language = scores[-1]
    if best >= 3 and best > scores[-2][0] and best * 6 >= len(words):
        return language
    return None


def language_mismatch(question: str, response: str, system_prompt: str | None = None) -> bool:
    """Inputs are case-folded by assess. Respect explicit language and translation requests."""
    system = (system_prompt or "").casefold()
    target = _OUTPUT.search(system) or _OUTPUT.search(question)
    if target:
        expected = target[1] or target[2]
    elif (_TRANSLATION.search(question) or _TRANSLATION.search(system)
          or re.search(r"\b(?:in|into) (?:chinese|russian|japanese|korean|arabic)\b", question + " " + system)):
        return False
    elif _HINGLISH.search(question):
        expected = "hinglish"
    elif _ENGLISH.search(question):
        expected = "english"
    else:
        return False
    actual = _prose_language(response)
    if expected == "hinglish":
        return actual not in (None, "english", "hindi")
    return actual is not None and actual != expected
