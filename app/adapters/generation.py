"""Effective generation settings shared by requests and cache identities."""

DEFAULT_MAX_OUTPUT_TOKENS = 8192


def openai_generation_settings(model):
    settings = {
        "model": model.name,
        "stream": False,
        "max_completion_tokens": getattr(model, "max_tokens", None) or DEFAULT_MAX_OUTPUT_TOKENS,
    }
    effort = getattr(model, "reasoning_effort", None)
    if effort:
        settings["reasoning_effort"] = effort
    return settings
