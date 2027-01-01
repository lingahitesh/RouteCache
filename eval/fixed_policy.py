"""Keep matched benchmark passes on the same thresholds in an isolated process."""
from unittest.mock import patch


def freeze_thresholds(stack, cfg):
    if cfg.tuning.mode == "auto":
        stack.enter_context(patch.object(cfg.tuning, "mode", "shadow"))
        stack.enter_context(patch.object(cfg.tuning, "canary_path", None))
