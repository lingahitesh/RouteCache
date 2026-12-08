"""
Persistent dashboard settings. Plain JSON, no Qt, so it is trivially testable.

Location (override the whole folder with the ROUTECACHE_DASHBOARD_HOME environment variable):
    Windows  %APPDATA%\\RouteCacheDashboard\\settings.json
    macOS    ~/Library/Application Support/RouteCacheDashboard/settings.json
    Linux    $XDG_CONFIG_HOME or ~/.config /RouteCacheDashboard/settings.json

Loading never raises: a missing file gives defaults; a corrupt file is moved aside to
settings.json.corrupt and defaults are used; unknown keys are ignored; out-of-range values are clamped.
Saving is atomic (write to a temp file, then replace), so a crash cannot leave a half-written file.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

APP_DIR_NAME = "RouteCacheDashboard"
DEFAULT_URL = "http://127.0.0.1:8000"


def settings_dir() -> Path:
    env = os.environ.get("ROUTECACHE_DASHBOARD_HOME")
    if env:
        return Path(env)
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / APP_DIR_NAME


def settings_path() -> Path:
    return settings_dir() / "settings.json"


def log_path() -> Path:
    return settings_dir() / "dashboard.log"


@dataclass
class Settings:
    server_url: str = DEFAULT_URL
    refresh_seconds: int = 5            # how often live pages poll the backend
    analytics_window: int = 5000        # analyze only the most recent N requests (0 = all history)
    last_page: str = "overview"
    playground_single_turn: bool = True  # backend cache ignores earlier turns; see INTEGRATION.md
    window_width: int = 1360
    window_height: int = 860
    window_x: int | None = None
    window_y: int | None = None
    window_maximized: bool = False

    # -- validation ---------------------------------------------------
    def normalise(self) -> "Settings":
        url = (self.server_url or DEFAULT_URL).strip().rstrip("/")
        self.server_url = url if "://" in url else "http://" + url
        self.refresh_seconds = min(max(int(self.refresh_seconds), 1), 300)
        self.analytics_window = min(max(int(self.analytics_window), 0), 1_000_000)
        self.window_width = min(max(int(self.window_width), 900), 10_000)
        self.window_height = min(max(int(self.window_height), 600), 10_000)
        self.last_page = str(self.last_page or "overview")
        self.playground_single_turn = bool(self.playground_single_turn)
        self.window_maximized = bool(self.window_maximized)
        return self

    # -- persistence --------------------------------------------------
    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        path = path or settings_path()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("settings file is not a JSON object")
        except FileNotFoundError:
            return cls().normalise()
        except (OSError, ValueError):
            try:                                       # keep the unreadable file for inspection
                path.replace(path.with_suffix(path.suffix + ".corrupt"))
            except OSError:
                pass
            return cls().normalise()
        known = {f.name for f in fields(cls)}
        data = {k: v for k, v in raw.items() if k in known}
        try:
            return cls(**data).normalise()
        except (TypeError, ValueError):                # a field had the wrong type
            good = cls()
            for k, v in data.items():
                try:
                    setattr(good, k, v)
                    good.normalise()
                except (TypeError, ValueError):
                    setattr(good, k, getattr(cls(), k))
            return good.normalise()

    def save(self, path: Path | None = None) -> None:
        path = path or settings_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(asdict(self.normalise()), indent=2), encoding="utf-8")
        os.replace(tmp, path)