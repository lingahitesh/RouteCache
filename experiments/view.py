"""A self-contained HTML view over the summary. No server or external assets."""
import json
from pathlib import Path


def render(summary):
    data = json.dumps(summary, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    return (Path(__file__).with_name("template.html").read_text(encoding="utf8")
            .replace("__SUMMARY__", data))
