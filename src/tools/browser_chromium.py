"""TOOL: web_app_controller

Controls ANY installed Chromium-based browser (Google Chrome, Chromium, Brave,
Edge, etc.) or Electron desktop app (VS Code, Discord, Slack, Spotify, Obsidian)
via Playwright over Chrome DevTools Protocol (CDP) — WITHOUT downloading
Playwright's bundled browser.

How connection & accounts work (Google Chrome 136+ official approach):
    1. If the target app is already running with `--remote-debugging-port`, this
       tool attaches directly to that running window (same tabs & sessions).
    2. Otherwise, it launches the system's installed app visibly in front of the
       user with `--remote-debugging-port=<port>`:
       - For Chrome/Chromium/Brave/Edge: uses a dedicated persistent GENO profile
         at `~/.local/share/geno/browser_profiles/<app>`. Sign in to your Google
         and web accounts ONCE inside GENO's browser window and they stay logged
         in permanently across all future sessions!
       - For Electron apps: uses the app's normal profile/account automatically.

Recommended AI workflow:
    1. Call `action="explore"` on `app_name` to inspect visible interactive DOM
       elements (`[button]`, `[link]`, `[input]`, `[textbox]`, ...).
    2. Use `navigate`, `click`, `type`, `press_key`, `read`, `scroll`, or
       `list_tabs` / `switch_tab` / `new_tab` / `close_tab`.
    3. For multi-step flows (e.g. open URL -> type query -> press Enter -> read),
       prefer `action="sequence"` with `steps=[...]` to run everything over ONE
       CDP connection.
    4. For native OS apps (Calculator, Nautilus, Settings, GTK/Qt apps), use
       `linux_app_controller` instead.

Supported actions:
    - list_tabs  : List all open tabs/windows (`[index] title — url`).
    - switch_tab : Switch active tab by `tab_index` or partial title/URL in `text_data`.
    - new_tab    : Open a new tab (optionally navigates to `text_data` URL).
    - close_tab  : Close the active tab (or `tab_index`).
    - navigate   : Navigate to URL in `text_data` (adds `https://` if missing).
    - explore    : List visible interactive DOM elements on the active page.
    - click      : Click `element_name` (CSS selector OR visible text/ARIA label).
    - type       : Fill `text_data` into `element_name` (CSS selector, label, or placeholder).
    - press_key  : Press a keyboard key/shortcut (`text_data`, e.g. `"Enter"`, `"Escape"`, `"Control+l"`).
    - read       : Read visible text of `element_name`, or clean main page text if `element_name=""`.
    - scroll     : Scroll `"down"`, `"up"`, `"top"`, or `"bottom"` (via `text_data`).
    - back / forward / reload : Page history and refresh controls.
    - sequence   : Execute a list of step dicts in order using `steps=[...]`:
                     {"action": "navigate", "text_data": "https://www.google.com"}
                     {"action": "type", "element_name": "textarea[name='q']", "text_data": "..."}
                     {"action": "press_key", "text_data": "Enter"}
                     {"action": "wait", "seconds": 2.0}
                     {"action": "read"}

Parameters:
    app_name      (str)        : Browser or Electron app name (e.g. `"chrome"`,
                                 `"google-chrome"`, `"brave"`, `"code"`, `"discord"`).
    action        (str)        : One of the supported actions above.
    element_name  (str)        : Target CSS selector OR visible label/text/placeholder.
    text_data     (str)        : URL, text to type, key name, scroll direction, or tab filter.
    steps         (list[dict]) : Ordered list of step dicts (or JSON string) for `sequence`.
    tab_index     (int | None) : Target tab index (0-based) for `switch_tab` / `close_tab` / actions.
    port          (int)        : Preferred CDP remote debugging port (default: 9222).
    user_data_dir (str | None) : Optional custom browser profile directory.
    delay         (float)      : Pause in seconds between `sequence` steps (default: 0.2).
    stop_on_error (bool)       : Stop `sequence` on first failed step (default: True).
    max_elements  (int)        : Max elements returned by `explore` (default: 150).

Returns:
    str : Human- and LLM-readable result string (success details, tab/element list,
          extracted page/element text, step-by-step sequence output, or `"Error: ..."`).
"""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

import psutil
from playwright.sync_api import Page, sync_playwright

APP_ALIASES: dict[str, tuple[str, ...]] = {
    "chrome": ("google-chrome-stable", "google-chrome", "chromium-browser", "chromium"),
    "google chrome": ("google-chrome-stable", "google-chrome"),
    "google-chrome": ("google-chrome-stable", "google-chrome"),
    "chromium": ("chromium-browser", "chromium"),
    "brave": ("brave-browser", "brave"),
    "edge": ("microsoft-edge-stable", "microsoft-edge"),
    "microsoft edge": ("microsoft-edge-stable", "microsoft-edge"),
    "vscode": ("code",),
    "vs code": ("code",),
    "visual studio code": ("code",),
    "discord": ("discord",),
    "slack": ("slack",),
    "spotify": ("spotify",),
    "obsidian": ("obsidian",),
}

BROWSER_NAMES: frozenset[str] = frozenset(
    {
        "chrome",
        "google chrome",
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "brave",
        "brave-browser",
        "edge",
        "microsoft-edge",
        "microsoft-edge-stable",
        "vivaldi",
        "opera",
    }
)

import sys

_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from paths import get_data_dir

PROFILE_ROOT: Path = get_data_dir() / "browser_profiles"
_CDP_PORT_RE = re.compile(r"--remote-debugging-port=(\d+)")
_CSS_HINT_RE = re.compile(r"^[#.\[]|[>\[\]=:]")
MAX_READ_CHARS: int = 4000
DEFAULT_CAPTCHA_TIMEOUT: float = 60.0


def _notify_user(title: str, body: str) -> None:
    print(f"[{title}] {body}")
    if shutil.which("notify-send"):
        try:
            subprocess.run(
                ["notify-send", "-u", "normal", title, body],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
        except Exception:
            pass


def _is_captcha_page(page: Page) -> bool:
    """Detect common CAPTCHA / anti-bot verification screens without bypassing them."""
    try:
        url = (page.url or "").lower()
        title = (page.title() or "").lower()
    except Exception:
        return False
    if "/sorry/" in url or "unusual traffic" in title or "just a moment" in title or "attention required" in title:
        return True
    try:
        return bool(
            page.locator(
                "iframe[src*='recaptcha'], iframe[src*='hcaptcha'], "
                "iframe[src*='challenges.cloudflare.com'], #captcha-form, "
                "form#captcha, .g-recaptcha, .h-captcha, .cf-turnstile"
            ).count()
            > 0
        )
    except Exception:
        return False


def _wait_for_human_captcha(page: Page, timeout: float = DEFAULT_CAPTCHA_TIMEOUT) -> bool:
    """Keep the visible browser tab open up to `timeout`s for the user to solve a CAPTCHA."""
    if not _is_captcha_page(page):
        return True

    try:
        page.bring_to_front()
    except Exception:
        pass
    _notify_user(
        "GENO — Human Verification Needed",
        f"A CAPTCHA appeared in the browser. Please solve it within {int(timeout)} seconds.",
    )
    deadline = time.monotonic() + float(timeout)
    while time.monotonic() < deadline:
        try:
            from agent.langchain_agent import is_turn_cancelled

            if is_turn_cancelled():
                return False
        except Exception:
            pass
        time.sleep(0.5)
        if page.is_closed():
            return False
        if not _is_captcha_page(page):
            time.sleep(1.0)
            return True
    return False


def _cdp_browser_name(port: int, timeout: float = 1.0) -> Optional[str]:
    """Return the CDP `Browser` banner (e.g. 'chrome/136...') if port is ready, else None."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=timeout) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                return str(data.get("Browser", "")).lower()
    except Exception:
        return None
    return None


def _cdp_is_ready(port: int, timeout: float = 1.0) -> bool:
    return _cdp_browser_name(port, timeout=timeout) is not None


def _pick_free_port(start_port: int) -> int:
    port = start_port
    while _cdp_is_ready(port, timeout=0.3) and port < start_port + 50:
        port += 1
    return port


def _resolve_executable(app_name: str) -> Optional[str]:
    key = app_name.strip().lower()
    candidates = APP_ALIASES.get(key, (key, key.replace(" ", "-")))
    for cmd in candidates:
        found = shutil.which(cmd)
        if found:
            return found
    return None


def _find_running_cdp_port(app_name: str) -> Optional[int]:
    """Check if a matching browser/Electron process is already running with CDP enabled."""
    key = app_name.strip().lower()
    aliases = {key, *APP_ALIASES.get(key, ())}
    for proc in psutil.process_iter(["name", "cmdline"]):
        try:
            name = (proc.info.get("name") or "").lower()
            cmdline = proc.info.get("cmdline") or []
            cmd_str = " ".join(cmdline).lower()
            if not any(alias in name or alias in cmd_str for alias in aliases):
                continue
            match = _CDP_PORT_RE.search(cmd_str)
            if match:
                port = int(match.group(1))
                if _cdp_is_ready(port):
                    return port
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return None


def _is_browser_app(app_name: str, executable: str) -> bool:
    return app_name.strip().lower() in BROWSER_NAMES or Path(executable).name.lower() in BROWSER_NAMES


def _ensure_cdp_port(
    app_name: str,
    port: int = 9222,
    user_data_dir: Optional[str | Path] = None,
    startup_timeout: float = 10.0,
) -> tuple[Optional[int], Optional[str]]:
    """Return an active CDP port for `app_name`, launching the installed app visibly if needed."""
    # 1. Reuse an already-running CDP instance for this specific app
    running_port = _find_running_cdp_port(app_name)
    if running_port is not None:
        return running_port, None

    # 2. If `port` already serves this app's browser type, reuse it; otherwise pick a free port
    executable = _resolve_executable(app_name)
    banner = _cdp_browser_name(port)
    if banner is not None:
        is_browser = _is_browser_app(app_name, executable or app_name)
        if (is_browser and "chrome" in banner) or (not is_browser and "electron" in banner):
            return port, None
        port = _pick_free_port(port + 1)

    # 3. Launch the installed system app visibly with its dedicated persistent GENO profile
    if not executable:
        return None, f"Could not find installed executable for '{app_name}'."

    cmd = [executable, f"--remote-debugging-port={port}"]
    if _is_browser_app(app_name, executable):
        profile_dir = (
            Path(user_data_dir).expanduser()
            if user_data_dir
            else PROFILE_ROOT / re.sub(r"[^a-z0-9_-]+", "_", app_name.strip().lower())
        )
        profile_dir.mkdir(parents=True, exist_ok=True)
        cmd.extend(
            [
                f"--user-data-dir={profile_dir}",
                "--no-first-run",
                "--no-default-browser-check",
            ]
        )

    try:
        subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        return None, f"Failed to launch '{executable}': {exc}"

    deadline = time.monotonic() + startup_timeout
    while time.monotonic() < deadline:
        if _cdp_is_ready(port):
            return port, None
        time.sleep(0.25)

    return None, (
        f"Launched '{executable}' on port {port}, but CDP did not respond within "
        f"{startup_timeout}s. (For Electron apps already open without CDP, close them first "
        "or start them with --remote-debugging-port=9222.)"
    )


def _all_pages(browser) -> list[Page]:
    pages: list[Page] = []
    for ctx in browser.contexts:
        pages.extend(ctx.pages)
    return pages


def _pick_page(browser, tab_index: Optional[int] = None) -> Page:
    pages = _all_pages(browser)
    if not pages:
        ctx = browser.contexts[0] if browser.contexts else browser.new_context()
        return ctx.new_page()
    if tab_index is not None and 0 <= tab_index < len(pages):
        return pages[tab_index]
    return pages[-1]


def _locate_element(page: Page, element_name: str, *, for_input: bool = False):
    """Resolve `element_name` whether it's a CSS selector or human-readable label/text."""
    target = element_name.strip()

    # Fast exact match for Set-of-Marks DOM IDs stamped by `explore` (e.g. "g14" or "[g14]")
    id_match = re.fullmatch(r"\[?(g\d+)\]?", target, flags=re.IGNORECASE)
    if id_match:
        gid = id_match.group(1).lower()
        return page.locator(f'[data-geno-id="{gid}"]').first

    if target.startswith("css="):
        raw_css = target[4:]
        vis = page.locator(raw_css).locator("visible=true").first
        try:
            if vis.count() > 0:
                return vis
        except Exception:
            pass
        return page.locator(raw_css).first

    if _CSS_HINT_RE.search(target):
        try:
            vis_loc = page.locator(target).locator("visible=true").first
            if vis_loc.count() > 0:
                return vis_loc
        except Exception:
            pass
        try:
            loc = page.locator(target).first
            if loc.count() > 0:
                return loc
        except Exception:
            pass

    t_low = target.lower()
    is_search_hint = any(k in t_low for k in ("search", "بحث", "combobox", "query", "input", "textbox", "textarea"))
    is_explicit_input_hint = any(
        k in t_low
        for k in (
            "input",
            "search_query",
            "combobox",
            "textbox",
            "textarea",
            "searchbox",
            "search box",
            "search bar",
            "مربع البحث",
            "خانة البحث",
        )
    )

    def _search_input_fallbacks() -> list:
        return [
            page.locator('input[name="search_query"]:visible').first,
            page.locator('input[type="search"]:visible').first,
            page.locator('input[name="q"]:visible, textarea[name="q"]:visible').first,
            page.locator('input[role="combobox"]:visible').first,
            page.locator(
                'input[placeholder*="search" i]:visible, input[placeholder*="بحث"]:visible'
            ).first,
            page.locator('input[aria-label*="search" i]:visible, input[aria-label*="بحث"]:visible').first,
        ]

    if for_input or is_explicit_input_hint:
        safe_target = target.replace("\\", "\\\\").replace('"', '\\"')
        candidates_list = [
            page.get_by_placeholder(target, exact=False).first,
            page.get_by_role("searchbox", name=target, exact=False).first,
            page.get_by_role("textbox", name=target, exact=False).first,
            page.get_by_role("combobox", name=target, exact=False).first,
            page.locator(
                f'input[aria-label*="{safe_target}" i]:visible, textarea[aria-label*="{safe_target}" i]:visible'
            ).first,
        ]
        if is_search_hint:
            candidates_list.extend(_search_input_fallbacks())
        candidates_list.append(page.get_by_label(target, exact=False).first)
        candidates = tuple(candidates_list)
    else:
        candidates_list = [
            page.get_by_role("button", name=target, exact=False).first,
            page.get_by_role("checkbox", name=target, exact=False).first,
            page.get_by_role("link", name=target, exact=False).first,
            page.get_by_role("tab", name=target, exact=False).first,
            page.get_by_role("menuitem", name=target, exact=False).first,
            page.get_by_role("switch", name=target, exact=False).first,
            page.get_by_label(target, exact=False).first,
            page.get_by_text(target, exact=False).first,
        ]
        if is_search_hint:
            candidates_list.extend(_search_input_fallbacks())
        candidates = tuple(candidates_list)

    for loc in candidates:
        try:
            if loc.count() > 0:
                return loc
        except Exception:
            continue

    return page.locator(target).first


def _read_page_text(page: Page) -> str:
    """Extract clean visible main content (including open Shadow DOM like chrome://settings)."""
    js = """() => {
        const root = document.querySelector('#search, main, [role="main"], article') || document.body;
        if (!root) return '';
        let text = (root.innerText || '').trim();
        if (!text) {
            const parts = [];
            const walk = (node) => {
                if (!node) return;
                if (node.nodeType === Node.TEXT_NODE) {
                    const t = (node.textContent || '').trim();
                    if (t) parts.push(t);
                    return;
                }
                if (node.nodeType !== Node.ELEMENT_NODE) return;
                const tag = node.tagName.toLowerCase();
                if (tag === 'script' || tag === 'style') return;
                const style = window.getComputedStyle(node);
                if (style && (style.display === 'none' || style.visibility === 'hidden')) return;
                if (node.shadowRoot) {
                    for (const child of node.shadowRoot.childNodes) walk(child);
                }
                for (const child of node.childNodes) walk(child);
            };
            walk(root);
            text = parts.join('\\n');
        } else {
            for (const noise of root.querySelectorAll('footer, [role="contentinfo"]')) {
                const t = (noise.innerText || '').trim();
                if (t) text = text.replace(t, '');
            }
        }
        return text.trim();
    }"""
    text = (page.evaluate(js) or "").strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text[:MAX_READ_CHARS]


def _explore_page(page: Page, max_elements: int) -> str:
    js = """(limit) => {
        const selector = [
            'a[href]', 'button', 'input', 'textarea', 'select',
            'cr-button', 'cr-icon-button', 'cr-checkbox', 'cr-toggle', 'cr-link-row',
            '[role="button"]', '[role="link"]', '[role="textbox"]',
            '[role="searchbox"]', '[role="tab"]', '[role="menuitem"]',
            '[role="checkbox"]', '[role="switch"]', '[role="option"]',
            '[contenteditable="true"]'
        ].join(',');
        const out = [];
        const seen = new Set();
        let seq = 0;

        const iconHint = (el) => {
            const svgTitle = el.querySelector('svg title');
            if (svgTitle && svgTitle.textContent) return svgTitle.textContent.trim();
            const testid = el.getAttribute('data-testid') || el.getAttribute('data-icon') || el.getAttribute('id') || '';
            if (testid) return testid.replace(/[-_]+/g, ' ').trim();
            const svg = el.querySelector('svg');
            if (svg) {
                const cls = String(svg.getAttribute('class') || '') + ' ' + String(el.getAttribute('class') || '');
                const m = cls.match(/\\b(trash|delete|remove|edit|pencil|copy|close|check|plus|add|more|menu|dots|ellipsis|eye|play|pause|settings|gear|search|refresh|download|upload)\\w*/i);
                if (m) return 'icon:' + m[0].toLowerCase();
                return 'icon-button';
            }
            return '';
        };

        const cardContext = (el, labelText) => {
            const row = el.closest('tr, [role="row"]');
            if (row) {
                const txt = (row.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 64);
                return txt ? ` (row: "${txt}")` : '';
            }
            const card = el.closest(
                'ytd-video-renderer, ytd-rich-item-renderer, ytd-channel-renderer, ytd-playlist-renderer, ' +
                'article, [role="listitem"], [data-testid*="card"], [data-testid*="result"], .result, .card'
            );
            if (!card) return '';
            let raw = (card.innerText || '').replace(/\\s+/g, ' ').trim();
            if (labelText && labelText.length >= 6) {
                raw = raw.replace(labelText, ' ').replace(/\\s+/g, ' ').trim();
            }
            const meta = raw.slice(0, 80).trim();
            return meta ? ` (meta: "${meta}")` : '';
        };

        const collect = (root) => {
            if (!root || out.length >= limit) return;
            for (const el of root.querySelectorAll(selector)) {
                if (out.length >= limit) break;
                if (seen.has(el)) continue;
                seen.add(el);
                const rect = el.getBoundingClientRect();
                if (rect.width === 0 || rect.height === 0) continue;
                const style = window.getComputedStyle(el);
                if (style.visibility === 'hidden' || style.display === 'none') continue;
                const role = el.getAttribute('role') || el.tagName.toLowerCase();
                let label = (
                    el.getAttribute('aria-label') ||
                    el.getAttribute('placeholder') ||
                    el.getAttribute('title') ||
                    el.getAttribute('label') ||
                    el.innerText ||
                    el.textContent ||
                    el.value ||
                    el.getAttribute('name') ||
                    ''
                ).replace(/\\s+/g, ' ').trim().slice(0, 80);

                if (!label) {
                    label = iconHint(el);
                }
                if (!label) continue;

                seq += 1;
                const gid = 'g' + seq;
                try { el.setAttribute('data-geno-id', gid); } catch (_) {}
                const ctx = cardContext(el, label);
                let linkTag = '';
                if (el.tagName === 'A') {
                    const href = String(el.getAttribute('href') || '');
                    if (href.includes('/playlist?list=')) linkTag = ' (playlist)';
                    else if (href.includes('/watch?v=') && href.includes('list=')) linkTag = ' (playlist-video)';
                    else if (href.includes('/watch?v=')) linkTag = ' (video)';
                    else if (href.startsWith('/@') || href.includes('/channel/') || href.includes('/c/')) linkTag = ' (channel)';
                }
                out.push(`[${gid}] [${role}] ${label}${linkTag}${ctx}`);
            }
            for (const el of root.querySelectorAll('*')) {
                if (out.length >= limit) break;
                if (el.shadowRoot) collect(el.shadowRoot);
            }
        };

        // On chrome://settings pages, inspect main settings content BEFORE the left sidebar menu
        const settingsUi = document.querySelector('settings-ui');
        if (settingsUi && settingsUi.shadowRoot) {
            const mainEl = settingsUi.shadowRoot.querySelector('settings-main');
            if (mainEl && mainEl.shadowRoot) collect(mainEl.shadowRoot);
        }
        // Inspect primary main/search content (including Filter/Sort controls & result cards) BEFORE sidebars
        const primaryArea = document.querySelector(
            'ytd-page-manager #primary, ytd-page-manager, main, [role="main"], #search'
        );
        if (primaryArea) collect(primaryArea);
        collect(document);
        return out;
    }"""
    elements = page.evaluate(js, max_elements) or []
    header = f"Page: {page.title()} ({page.url})"
    if not elements:
        return f"{header}\nNo visible interactive elements found."
    return (
        header
        + "\nAvailable DOM Elements (click any item using its ID like element_name='g14' or its label):\n"
        + "\n".join(elements)
    )


def _wait_settled_page_title(page: Page, prev_title: str = "", max_wait: float = 1.4) -> str:
    """Wait briefly after click/navigation for SPA pages (YouTube, GitHub, etc.) to update `document.title`."""
    deadline = time.monotonic() + max_wait
    title = ""
    while time.monotonic() < deadline:
        try:
            title = (page.title() or "").strip()
        except Exception:
            break
        clean_low = re.sub(r"^\(\d+\)\s*", "", title).strip().lower()
        if title and title != prev_title and clean_low not in ("youtube", "loading", "about:blank", "new tab"):
            return title
        time.sleep(0.2)
    return title


def _raise_os_browser_window(app_hint: str) -> None:
    """Best-effort raise of the browser OS window above other windows on X11/XWayland."""
    if not shutil.which("wmctrl"):
        return
    for token in (app_hint, "chrome", "chromium", "brave", "edge", "firefox"):
        if not token:
            continue
        try:
            proc = subprocess.run(
                ["wmctrl", "-a", token],
                capture_output=True,
                timeout=1.0,
                check=False,
            )
            if proc.returncode == 0:
                return
        except Exception:
            continue


def _execute_action(
    browser,
    page: Page,
    action: str,
    element_name: str = "",
    text_data: str = "",
    tab_index: Optional[int] = None,
    max_elements: int = 80,
) -> tuple[bool, str, Page]:
    """Execute one action on `page`. Returns `(ok, message, current_page)`."""
    action = action.strip().lower()

    if action == "list_tabs":
        pages = _all_pages(browser)
        lines = [f"[{i}] {p.title() or '(untitled)'} — {p.url}" for i, p in enumerate(pages)]
        return True, "Open Tabs:\n" + "\n".join(lines), page

    if action == "switch_tab":
        pages = _all_pages(browser)
        if tab_index is not None and 0 <= tab_index < len(pages):
            target_page = pages[tab_index]
            target_page.bring_to_front()
            return True, f"Switched to tab [{tab_index}]: {target_page.title()} ({target_page.url})", target_page
        query = text_data.strip().lower()
        if query:
            for idx, p in enumerate(pages):
                if query in (p.title() or "").lower() or query in (p.url or "").lower():
                    p.bring_to_front()
                    return True, f"Switched to tab [{idx}]: {p.title()} ({p.url})", p
        return False, "Error: Specify a valid 'tab_index' or matching 'text_data' for 'switch_tab'.", page

    if action == "new_tab":
        new_p = page.context.new_page()
        new_p.bring_to_front()
        if text_data.strip():
            url = text_data.strip()
            if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
                url = "https://" + url
            new_p.goto(url, wait_until="domcontentloaded", timeout=20000)
            return True, f"Opened new tab at {new_p.url} ({new_p.title()})", new_p
        return True, "Opened a new blank tab.", new_p

    if action == "close_tab":
        pages = _all_pages(browser)
        target_p = pages[tab_index] if (tab_index is not None and 0 <= tab_index < len(pages)) else page
        closed_url = target_p.url
        target_p.close()
        remaining = _all_pages(browser)
        next_page = remaining[-1] if remaining else page
        return True, f"Closed tab ({closed_url}).", next_page

    if action in {"open", "launch"}:
        page.bring_to_front()
        _raise_os_browser_window("chrome")
        if text_data.strip():
            url = text_data.strip()
            if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
                url = "https://" + url
            page.goto(url, wait_until="domcontentloaded", timeout=20000)
            title = _wait_settled_page_title(page, max_wait=1.2)
            return True, f"Opened {title or page.url or 'application'}.", page
        return True, f"Opened {page.title() or page.url or 'application'}.", page

    if action in {"navigate", "goto"}:
        if not text_data.strip():
            return False, "Error: 'text_data' (URL) is required for 'navigate'.", page
        url = text_data.strip()
        if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
            url = "https://" + url
        page.bring_to_front()
        _raise_os_browser_window("chrome")
        prev_t = ""
        try:
            prev_t = (page.title() or "").strip()
        except Exception:
            pass
        page.goto(url, wait_until="domcontentloaded", timeout=20000)
        if not _wait_for_human_captcha(page):
            try:
                page.close()
            except Exception:
                pass
            return False, f"Blocked: CAPTCHA was not solved within {int(DEFAULT_CAPTCHA_TIMEOUT)}s; closed tab.", page
        title = _wait_settled_page_title(page, prev_title=prev_t, max_wait=1.4)
        parked_low = f"{page.url} {title}".lower()
        parked_note = (
            " [NOTE: This domain is parked / for sale — NOT the real official website! "
            "Use web_search to find the official URL (e.g. .net/.org/.io/.eg) instead of guessing.]"
            if any(tok in parked_low for tok in ("forsale.godaddy.com", "is for sale", "sedo.com", "afternic.com", "dan.com", "hugedomains.com"))
            else ""
        )
        return True, f"Navigated to {page.url} ({title}){parked_note}", page

    if action == "explore":
        page.bring_to_front()
        raw_target = text_data.strip()
        if raw_target and re.match(r"^(?:https?://|www\.)", raw_target, re.IGNORECASE):
            nav_url = raw_target if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw_target) else ("https://" + raw_target)
            cur_u = ""
            try:
                cur_u = (page.url or "").strip()
            except Exception:
                pass
            if nav_url.rstrip("/") != cur_u.rstrip("/"):
                _raise_os_browser_window("chrome")
                page.goto(nav_url, wait_until="domcontentloaded", timeout=20000)
                if not _wait_for_human_captcha(page):
                    try:
                        page.close()
                    except Exception:
                        pass
                    return False, f"Blocked: CAPTCHA was not solved within {int(DEFAULT_CAPTCHA_TIMEOUT)}s; closed tab.", page
                _wait_settled_page_title(page, max_wait=1.2)
        eff_max = max(35, min(int(max_elements or 80), 150))
        return True, _explore_page(page, eff_max), page

    if action in {"click", "click_text"}:
        target_el = element_name.strip() or text_data.strip()
        if not target_el:
            return False, "Error: 'element_name' is required for 'click'.", page
        element_name = target_el
        page.bring_to_front()
        _raise_os_browser_window("chrome")
        prev_t = ""
        prev_url = ""
        try:
            prev_t = (page.title() or "").strip()
            prev_url = (page.url or "").strip()
        except Exception:
            pass
        loc = _locate_element(page, element_name, for_input=False)
        try:
            try:
                loc.scroll_into_view_if_needed(timeout=2500)
            except Exception:
                pass
            loc.click(timeout=4500)
            title = _wait_settled_page_title(page, prev_title=prev_t, max_wait=1.5)
            after_url = (page.url or "").strip()
            note = (
                " [NOTE: page URL did NOT change — if you intended to open a specific item/link/video, "
                "call explore (with >=40 elements) and click the actual content link instead of a header/menu button, or use screen_gui.]"
                if prev_url and after_url == prev_url
                else ""
            )
            return True, f"Clicked '{element_name}'. Current page: {title} ({after_url}){note}", page
        except Exception as first_exc:
            try:
                loc.click(force=True, timeout=3000)
                title = _wait_settled_page_title(page, prev_title=prev_t, max_wait=1.5)
                after_url = (page.url or "").strip()
                note = (
                    " [NOTE: page URL did NOT change — if you intended to open a specific item/link/video, "
                    "call explore (with >=40 elements) and click the actual content link instead of a header/menu button, or use screen_gui.]"
                    if prev_url and after_url == prev_url
                    else ""
                )
                return True, f"Clicked '{element_name}' (force). Current page: {title} ({after_url}){note}", page
            except Exception:
                hint_buttons = ""
                try:
                    labels = page.evaluate(
                        """() => Array.from(document.querySelectorAll('button, [role="button"], a[href]'))
                            .map(el => (el.innerText || el.getAttribute('aria-label') || '').trim().replace(/\\s+/g, ' '))
                            .filter(t => t.length >= 2 && t.length <= 60)
                            .slice(0, 14)"""
                    ) or []
                    uniq = list(dict.fromkeys(labels))[:12]
                    if uniq:
                        hint_buttons = " Visible buttons on page: [" + ", ".join(uniq) + "]."
                except Exception:
                    pass
                return (
                    False,
                    f"Error: Could not click '{element_name}' via Playwright ({str(first_exc)[:120]}).{hint_buttons} "
                    "Retry with an exact visible label above, or fall back to screen_gui(action='click_text', target_text=...).",
                    page,
                )

    if action in {"type", "fill"}:
        if text_data == "":
            return False, "Error: 'text_data' is required for 'type'.", page
        page.bring_to_front()
        if not element_name.strip():
            page.keyboard.type(text_data)
            return True, f"Typed '{text_data}' into the currently focused element.", page
        loc = _locate_element(page, element_name, for_input=True)
        loc.wait_for(state="visible", timeout=5000)
        try:
            loc.click(timeout=3500)
        except Exception:
            loc.click(force=True, timeout=2500)
        try:
            loc.fill(text_data, timeout=4000)
        except Exception:
            page.keyboard.press("Control+a")
            page.keyboard.type(text_data)
        return True, f"Typed '{text_data}' into '{element_name}'.", page

    if action == "press_key":
        key_combo = text_data.strip()
        if not key_combo:
            return False, "Error: 'text_data' (key name) is required for 'press_key'.", page
        # Normalize common LLM shortcut aliases (e.g. "Ctrl+Shift+I" -> "Control+Shift+I")
        key_combo = re.sub(r"\bCtrl\b", "Control", key_combo, flags=re.IGNORECASE)
        page.bring_to_front()
        page.keyboard.press(key_combo)
        if key_combo.lower() in {"enter", "return"}:
            time.sleep(1.0)
            if not _wait_for_human_captcha(page):
                try:
                    page.close()
                except Exception:
                    pass
                return False, f"Blocked: CAPTCHA was not solved within {int(DEFAULT_CAPTCHA_TIMEOUT)}s; closed tab.", page
        return True, f"Pressed key '{key_combo}'.", page

    if action == "read":
        if not _wait_for_human_captcha(page):
            try:
                page.close()
            except Exception:
                pass
            return False, f"Blocked: CAPTCHA was not solved within {int(DEFAULT_CAPTCHA_TIMEOUT)}s; closed tab.", page
        if element_name.strip():
            loc = _locate_element(page, element_name, for_input=False)
            content = (loc.inner_text(timeout=10000) or "").strip()
            if not content:
                return False, f"Element '{element_name}' has no readable text.", page
            return True, f"Content of '{element_name}':\n{content[:MAX_READ_CHARS]}", page
        body = _read_page_text(page)
        return True, f"Page: {page.title()} ({page.url})\n{body}", page

    if action == "scroll":
        direction = (text_data or "down").strip().lower()
        if direction == "up":
            page.mouse.wheel(0, -600)
        elif direction == "top":
            page.evaluate("window.scrollTo(0, 0)")
        elif direction == "bottom":
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        else:
            page.mouse.wheel(0, 600)
        return True, f"Scrolled {direction}.", page

    if action == "back":
        page.go_back(wait_until="domcontentloaded", timeout=15000)
        return True, f"Navigated back to {page.url}", page

    if action == "forward":
        page.go_forward(wait_until="domcontentloaded", timeout=15000)
        return True, f"Navigated forward to {page.url}", page

    if action == "reload":
        page.reload(wait_until="domcontentloaded", timeout=15000)
        return True, f"Reloaded {page.url}", page

    return False, f"Error: Unknown action '{action}'.", page


def _first_step_str(step: dict[str, Any], keys: tuple[str, ...]) -> str:
    for k in keys:
        val = step.get(k)
        if val is not None and str(val).strip():
            return str(val)
    return ""


def close_web_browser(app_name: str = "chrome", port: int = 9222) -> str:
    """Close GENO's managed Chromium-based browser window cleanly."""
    app_clean = (app_name or "chrome").strip() or "chrome"
    profile_dir = str((PROFILE_ROOT / _safe_profile_name(app_clean)).resolve())
    closed = 0

    # 1. Try graceful CDP Browser.close if a debugging port is open
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            cmdline = " ".join(proc.info.get("cmdline") or [])
            if not cmdline:
                continue
            matches_profile = profile_dir in cmdline
            matches_port = f"--remote-debugging-port={port}" in cmdline
            if not (matches_profile or matches_port):
                continue
            proc.terminate()
            closed += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    if closed > 0:
        return f"Closed GENO's {app_clean} browser window ({closed} process(es))."

    # 2. Fallback: close visible user processes matching the browser binary
    binaries = {b.lower() for b in APP_ALIASES.get(app_clean.lower(), (app_clean.lower(),))}
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            pname = (proc.info.get("name") or "").lower()
            if pname in binaries or any(b in pname for b in binaries):
                proc.terminate()
                closed += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    if closed > 0:
        return f"Closed {app_clean} ({closed} process(es))."
    return f"{app_clean} does not appear to be running."


def web_app_controller(
    app_name: str = "chrome",
    action: str = "explore",
    element_name: str = "",
    text_data: str = "",
    url: str = "",
    steps: Optional[list[dict[str, Any]] | str] = None,
    tab_index: Optional[int] = None,
    port: int = 9222,
    user_data_dir: Optional[str | Path] = None,
    delay: float = 0.2,
    stop_on_error: bool = True,
    max_elements: int = 80,
) -> str:
    action = action.strip().lower()
    if not text_data and url:
        text_data = url
    if action in {"open", "launch"} and steps:
        action = "sequence"
    if not app_name.strip():
        app_name = "chrome"
    if action in {"close_browser", "quit", "exit"}:
        return close_web_browser(app_name, port=port)

    cdp_port, err = _ensure_cdp_port(app_name, port=port, user_data_dir=user_data_dir)
    if cdp_port is None:
        return f"Error: {err}"

    try:
        with sync_playwright() as p:
            browser = p.chromium.connect_over_cdp(f"http://127.0.0.1:{cdp_port}", timeout=15000)
            try:
                page = _pick_page(browser, tab_index=tab_index)
                page.set_default_timeout(20000)
                page.set_default_navigation_timeout(20000)

                if action == "sequence":
                    if isinstance(steps, str):
                        try:
                            steps = json.loads(steps)
                        except json.JSONDecodeError:
                            try:
                                steps = ast.literal_eval(steps)
                            except Exception as exc:
                                return f"Error: Invalid JSON for 'steps': {exc}"
                    if not isinstance(steps, list) or not steps:
                        return "Error: 'steps' must be a non-empty list of step dicts for 'sequence'."

                    results: list[str] = []
                    total = len(steps)
                    carry_input_element = ""
                    for idx, step in enumerate(steps, start=1):
                        if isinstance(step, dict) and not step.get("action") and len(step) == 1:
                            only_k, only_v = next(iter(step.items()))
                            if str(only_k).lower() in {"navigate", "goto", "click", "type", "fill", "press_key", "scroll", "explore", "open"}:
                                step = (
                                    {"action": only_k, "element_name": str(only_v)}
                                    if str(only_k).lower() == "click"
                                    else {"action": only_k, "text_data": str(only_v)}
                                )
                        if not isinstance(step, dict) or not step.get("action"):
                            results.append(f"Step {idx}/{total} failed: step must be a dict with 'action'.")
                            if stop_on_error:
                                break
                            continue

                        step_action = str(step["action"]).strip().lower()
                        if step_action == "wait":
                            secs = max(0.0, min(float(step.get("seconds", 0.5)), 15.0))
                            time.sleep(secs)
                            results.append(f"Step {idx}/{total}: Waited {secs}s.")
                            continue

                        step_elem = _first_step_str(
                            step,
                            (
                                "element_name",
                                "element",
                                "selector",
                                "target",
                                "name",
                                "field",
                                "label",
                                "placeholder",
                                "input",
                            ),
                        )
                        if step_action in {"type", "fill"} and not step_elem and carry_input_element:
                            step_elem = carry_input_element
                        carry_input_element = ""

                        ok, msg, page = _execute_action(
                            browser,
                            page,
                            action=step_action,
                            element_name=step_elem,
                            text_data=_first_step_str(
                                step, ("text_data", "key", "keys", "shortcut", "text", "url", "value", "direction")
                            ),
                            tab_index=step.get("tab_index"),
                            max_elements=max_elements,
                        )
                        if not ok and step_action == "click" and idx < total:
                            next_step = steps[idx]
                            next_act = str(next_step.get("action", "")).strip().lower() if isinstance(next_step, dict) else ""
                            if next_act in {"type", "fill"}:
                                # `type`/`fill` already locates, clicks, and focuses the input box with full input fallbacks.
                                carry_input_element = step_elem or "search"
                                results.append(
                                    f"Step {idx}/{total}: Soft-skipped pre-click on '{step_elem}' (next '{next_act}' step will focus input directly)."
                                )
                                continue
                        results.append(f"Step {idx}/{total}: {msg}")
                        if not ok and stop_on_error:
                            break
                        if idx < total and delay > 0:
                            time.sleep(delay)

                    return "\n".join(results)

                _, msg, _ = _execute_action(
                    browser,
                    page,
                    action=action,
                    element_name=element_name,
                    text_data=text_data,
                    tab_index=tab_index,
                    max_elements=max_elements,
                )
                return msg
            finally:
                # Disconnects CDP client only; keeps the user's browser/Electron app open
                try:
                    browser.close()
                except Exception:
                    pass
    except Exception as exc:
        return f"Failed to execute '{action}' on '{app_name}': {exc}"


if __name__ == "__main__":
    # Opens GENO's dedicated persistent Google Chrome visibly and searches for gold prices
    search_steps = [
        {"action": "navigate", "text_data": "https://www.google.com"},
        {"action": "wait", "seconds": 1.0},
        {
            "action": "type",
            "element_name": "textarea[name='q'], input[name='q']",
            "text_data": "اسعار الذهب اليوم",
        },
        {"action": "press_key", "text_data": "Enter"},
        {"action": "wait", "seconds": 2.5},
        {"action": "read"},
    ]

    print("--- Running Google Chrome Gold Price Search Test ---")
    print(web_app_controller("chrome", "sequence", steps=search_steps))
    print("--- Test Complete ---")
