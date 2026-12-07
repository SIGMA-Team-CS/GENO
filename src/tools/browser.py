"""TOOL: browser_controller

Unified Linux web browser controller that automatically detects and uses the
user's OS default web browser (via `xdg-settings` / `xdg-mime`), instead of
hardcoding Google Chrome.

Supports:
    - Firefox (Gecko engine via `firefox_controller` / Selenium)
    - Chromium-family browsers (Google Chrome, Chromium, Brave, Microsoft Edge,
      Vivaldi, Opera) and Electron apps (VS Code, Discord, Slack, Spotify,
      Obsidian) via `web_app_controller` / Playwright CDP.

Supported actions:
    - open / navigate / explore / click / type / press_key / read / scroll
    - back / forward / reload
    - list_tabs / switch_tab / new_tab / close_tab / close_browser
    - default_browser (reports which browser is currently set as OS default)
    - sequence (multi-step browser workflow in ONE call)
"""

from __future__ import annotations

import shutil
import subprocess
from typing import Any, Optional

try:
    from .browser_chromium import APP_ALIASES, close_web_browser, web_app_controller
    from .browser_firefox import close_firefox, firefox_controller
except ImportError:
    from browser_chromium import APP_ALIASES, close_web_browser, web_app_controller  # type: ignore[no-redef]
    from browser_firefox import close_firefox, firefox_controller  # type: ignore[no-redef]


_DESKTOP_BROWSER_PATTERNS: tuple[tuple[str, tuple[str, str]], ...] = (
    ("firefox", ("firefox", "firefox")),
    ("librewolf", ("firefox", "firefox")),
    ("waterfox", ("firefox", "firefox")),
    ("zen", ("firefox", "firefox")),
    ("google-chrome", ("chromium", "chrome")),
    ("chrome", ("chromium", "chrome")),
    ("brave", ("chromium", "brave")),
    ("microsoft-edge", ("chromium", "edge")),
    ("edge", ("chromium", "edge")),
    ("chromium", ("chromium", "chromium")),
    ("vivaldi", ("chromium", "vivaldi")),
    ("opera", ("chromium", "opera")),
)

_BROWSER_FALLBACK_ORDER: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("chromium", "chrome", ("google-chrome-stable", "google-chrome")),
    ("firefox", "firefox", ("firefox", "/snap/bin/firefox")),
    ("chromium", "chromium", ("chromium-browser", "chromium")),
    ("chromium", "brave", ("brave-browser", "brave")),
    ("chromium", "edge", ("microsoft-edge-stable", "microsoft-edge")),
    ("chromium", "vivaldi", ("vivaldi-stable", "vivaldi")),
    ("chromium", "opera", ("opera",)),
)

_EXPLICIT_ALIASES: dict[str, tuple[str, str]] = {
    "firefox": ("firefox", "firefox"),
    "فايرفوكس": ("firefox", "firefox"),
    "فاير فوكس": ("firefox", "firefox"),
    "mozilla": ("firefox", "firefox"),
    "chrome": ("chromium", "chrome"),
    "google chrome": ("chromium", "chrome"),
    "google-chrome": ("chromium", "chrome"),
    "كروم": ("chromium", "chrome"),
    "جوجل كروم": ("chromium", "chrome"),
    "chromium": ("chromium", "chromium"),
    "كروميوم": ("chromium", "chromium"),
    "brave": ("chromium", "brave"),
    "بريف": ("chromium", "brave"),
    "edge": ("chromium", "edge"),
    "microsoft edge": ("chromium", "edge"),
    "ايدج": ("chromium", "edge"),
    "إيدج": ("chromium", "edge"),
    "vivaldi": ("chromium", "vivaldi"),
    "opera": ("chromium", "opera"),
    "اوبرا": ("chromium", "opera"),
    "أوبرا": ("chromium", "opera"),
}


def _query_xdg_default_desktop() -> str:
    """Ask XDG for the user's configured default browser `.desktop` file."""
    commands = (
        ["xdg-settings", "get", "default-web-browser"],
        ["xdg-mime", "query", "default", "x-scheme-handler/https"],
        ["xdg-mime", "query", "default", "x-scheme-handler/http"],
    )
    for cmd in commands:
        if not shutil.which(cmd[0]):
            continue
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=2,
                check=False,
            )
            val = (proc.stdout or "").strip()
            if proc.returncode == 0 and val:
                return val
        except Exception:
            continue
    return ""


def _parse_desktop_id(desktop_id: str) -> Optional[tuple[str, str]]:
    """Map an XDG `.desktop` identifier (e.g. `com.google.Chrome.desktop`) to `(engine, app_name)`."""
    low = (desktop_id or "").strip().lower()
    if not low:
        return None
    for token, target in _DESKTOP_BROWSER_PATTERNS:
        if token in low:
            return target
    return None


def _is_browser_installed(engine: str, app_name: str) -> bool:
    if engine == "firefox":
        return bool(shutil.which("firefox") or shutil.which("/snap/bin/firefox"))
    candidates = APP_ALIASES.get(app_name, (app_name,))
    if any(shutil.which(c) for c in candidates):
        return True
    # Also recognize Flatpak-installed Chromium browsers (`flatpak run com.google.Chrome`, etc.)
    flatpak_bins = (
        "/var/lib/flatpak/exports/bin",
        str(__import__("pathlib").Path.home() / ".local" / "share" / "flatpak" / "exports" / "bin"),
    )
    for bdir in flatpak_bins:
        for cand in candidates:
            if __import__("os").path.exists(__import__("os").path.join(bdir, cand)):
                return True
    return False


def get_default_browser() -> tuple[str, str]:
    """Return `(engine, app_name)` for the user's OS default browser.

    `engine` is either `"firefox"` or `"chromium"`.
    `app_name` is a canonical browser name (`"firefox"`, `"chrome"`, `"brave"`,
    `"edge"`, `"chromium"`, `"vivaldi"`, `"opera"`).
    """
    desktop_id = _query_xdg_default_desktop()
    parsed = _parse_desktop_id(desktop_id)
    if parsed and _is_browser_installed(*parsed):
        return parsed

    for engine, app_name, binaries in _BROWSER_FALLBACK_ORDER:
        if any(shutil.which(b) for b in binaries):
            return engine, app_name

    # Last fallback if PATH detection failed
    return parsed or ("chromium", "chrome")


def resolve_browser_target(browser: str = "default") -> tuple[str, str]:
    """Resolve an explicit browser/Electron name or `"default"` -> `(engine, app_name)`."""
    raw = (browser or "").strip().lower()
    if not raw or raw in {"default", "auto", "system", "الافتراضي", "المتصفح الافتراضي"}:
        return get_default_browser()

    if raw in _EXPLICIT_ALIASES:
        return _EXPLICIT_ALIASES[raw]

    for key, target in _EXPLICIT_ALIASES.items():
        if key in raw:
            return target

    # Electron apps or custom Chromium binaries (e.g. `code`, `discord`, `slack`, `spotify`)
    return "chromium", raw


def browser_controller(
    action: Optional[str] = "explore",
    browser: Optional[str] = "default",
    element_name: Optional[str] = "",
    text_data: Optional[str] = "",
    url: Optional[str] = "",
    steps: Optional[list[dict[str, Any]] | str] = None,
    tab_index: Optional[int] = None,
    max_elements: Optional[int] = 80,
) -> str:
    """Unified web browser controller defaulting to the user's OS default browser."""
    act = (action or "explore").strip().lower()
    browser_s = (browser or "default").strip() or "default"
    elem_s = element_name or ""
    txt_s = text_data or ""
    url_s = url or ""
    max_el = int(max_elements) if max_elements is not None else 80

    if act in {"default_browser", "which_browser", "get_default"}:
        engine, app_name = get_default_browser()
        desktop_id = _query_xdg_default_desktop() or "unknown"
        return f"Default browser: {app_name} (engine: {engine}, desktop: {desktop_id})."

    engine, app_name = resolve_browser_target(browser_s)

    if act in {"close_browser", "quit", "exit"}:
        if engine == "firefox":
            return close_firefox()
        return close_web_browser(app_name)

    if engine == "firefox":
        return firefox_controller(
            action=act,
            element_name=elem_s,
            text_data=txt_s,
            url=url_s,
            steps=steps,
            tab_index=tab_index,
            max_elements=max_el,
        )

    return web_app_controller(
        app_name=app_name,
        action=act,
        element_name=elem_s,
        text_data=txt_s,
        url=url_s,
        steps=steps,
        tab_index=tab_index,
        max_elements=max_el,
    )


if __name__ == "__main__":
    import sys

    print("=== Running browser (unified default-browser) self-tests ===")
    # 1. XDG `.desktop` ID parsing
    assert _parse_desktop_id("firefox_firefox.desktop") == ("firefox", "firefox")
    assert _parse_desktop_id("com.google.Chrome.desktop") == ("chromium", "chrome")
    assert _parse_desktop_id("google-chrome.desktop") == ("chromium", "chrome")
    assert _parse_desktop_id("brave-browser.desktop") == ("chromium", "brave")
    assert _parse_desktop_id("microsoft-edge.desktop") == ("chromium", "edge")
    print("[PASS] 1. Desktop ID -> (engine, browser) mapping")

    # 2. Explicit Arabic & English browser alias resolution
    assert resolve_browser_target("فايرفوكس") == ("firefox", "firefox")
    assert resolve_browser_target("كروم") == ("chromium", "chrome")
    assert resolve_browser_target("brave") == ("chromium", "brave")
    print("[PASS] 2. Bilingual browser alias resolution")

    # 3. Live OS default browser detection
    print("\n--- Detected OS Default Browser ---")
    print(browser_controller("default_browser"))

    if "--live" in sys.argv:
        print("\n--- Live Default Browser Test (open example.com & read) ---")
        print(browser_controller("navigate", url="https://example.com"))
        print(browser_controller("read"))
    else:
        print("\n(Run with `--live` to open https://example.com in your OS default browser.)")
    print("=== browser self-tests complete! ===")
