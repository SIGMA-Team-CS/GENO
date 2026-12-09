"""TOOL: firefox_controller

Controls Ubuntu's installed Mozilla Firefox (Gecko engine) via Selenium 4 +
WebDriver BiDi — WITHOUT downloading any extra browser binary.

Ubuntu Snap & persistent profile support:
    - Uses Ubuntu's installed Firefox directly (`/snap/bin/firefox` or `/usr/bin/firefox`).
    - Automatically handles Ubuntu's Snap Firefox confinement (uses the Snap's
      built-in `firefox.geckodriver` when available and stores GENO's persistent
      profile under `~/snap/firefox/common/geno_profile`, or
      `~/.local/share/geno/browser_profiles/firefox` on non-Snap Linux).
    - Keeps ONE visible Firefox window open across tool calls (`headless=False`)
      so your logins and sessions stay saved permanently.

Requires Selenium (~10 MB):
    ./venv/bin/pip install selenium

Recommended AI workflow:
    1. Call `action="explore"` to inspect visible interactive DOM elements.
    2. Use `navigate`, `click`, `type`, `press_key`, `read`, `scroll`, or
       tab actions (`list_tabs`, `switch_tab`, `new_tab`, `close_tab`).
    3. For multi-step flows (open URL -> type -> press Enter -> read), prefer
       `action="sequence"` with `steps=[...]`.
    4. Call `action="close_browser"` when done if you want to close Firefox.

Supported actions:
    - list_tabs     : List all open Firefox tabs (`[index] title — url`).
    - switch_tab    : Switch active tab by `tab_index` or partial title/URL in `text_data`.
    - new_tab       : Open a new tab (optionally navigates to `text_data` URL).
    - close_tab     : Close the active tab (or `tab_index`).
    - navigate      : Navigate to URL in `text_data` (adds `https://` if missing).
    - explore       : List visible interactive DOM elements on the active page.
    - click         : Click `element_name` (CSS selector OR visible text/ARIA label).
    - type          : Fill `text_data` into `element_name` (CSS selector, label, or placeholder).
    - press_key     : Press a keyboard key (`text_data`, e.g. `"Enter"`, `"Escape"`, `"Tab"`).
    - read          : Read visible text of `element_name`, or clean main page text if `element_name=""`.
    - scroll        : Scroll `"down"`, `"up"`, `"top"`, or `"bottom"` (via `text_data`).
    - back / forward / reload : Page history and refresh controls.
    - close_browser : Close GENO's managed Firefox window cleanly.
    - sequence      : Execute a list of step dicts in order using `steps=[...]`:
                        {"action": "navigate", "text_data": "https://www.google.com"}
                        {"action": "type", "element_name": "textarea[name='q']", "text_data": "..."}
                        {"action": "press_key", "text_data": "Enter"}
                        {"action": "wait", "seconds": 2.0}
                        {"action": "read"}

Parameters:
    action        (str)        : One of the supported actions above.
    element_name  (str)        : Target CSS selector OR visible label/text/placeholder.
    text_data     (str)        : URL, text to type, key name, scroll direction, or tab filter.
    steps         (list[dict]) : Ordered list of step dicts (or JSON string) for `sequence`.
    tab_index     (int | None) : Target tab index (0-based) for `switch_tab` / `close_tab`.
    profile_dir   (str | None) : Optional custom Firefox profile directory.
    delay         (float)      : Pause in seconds between `sequence` steps (default: 0.2).
    stop_on_error (bool)       : Stop `sequence` on first failed step (default: True).
    max_elements  (int)        : Max elements returned by `explore` (default: 150).

Returns:
    str : Human- and LLM-readable result string (success details, tab/element list,
          extracted page/element text, step-by-step sequence output, or `"Error: ..."`).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

_driver: Any = None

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


def _is_captcha_page(driver: Any) -> bool:
    """Detect common human-verification / CAPTCHA screens without attempting to bypass them."""
    try:
        url = (driver.current_url or "").lower()
        title = (driver.title or "").lower()
    except Exception:
        return False
    if "/sorry/" in url or "unusual traffic" in title or "just a moment" in title or "attention required" in title:
        return True
    try:
        js = """
        return Boolean(
            document.querySelector(
                "iframe[src*='recaptcha'], iframe[src*='hcaptcha'], iframe[src*='challenges.cloudflare.com'], " +
                "#captcha-form, form#captcha, .g-recaptcha, .h-captcha, .cf-turnstile"
            )
        );
        """
        return bool(driver.execute_script(js))
    except Exception:
        return False


def _wait_for_human_captcha(driver: Any, timeout: float = DEFAULT_CAPTCHA_TIMEOUT) -> bool:
    """Keep the visible Firefox window open up to `timeout`s for the user to solve a CAPTCHA.

    Returns True if no CAPTCHA is present or the user solved it; False if timed out.
    """
    if not _is_captcha_page(driver):
        return True

    _notify_user(
        "GENO — Human Verification Needed",
        f"A CAPTCHA appeared in Firefox. Please solve it within {int(timeout)} seconds.",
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
        if not _driver_is_alive(driver):
            return False
        if not _is_captcha_page(driver):
            # Wait for the post-CAPTCHA target page to finish loading & rendering
            settle_deadline = time.monotonic() + 5.0
            while time.monotonic() < settle_deadline:
                try:
                    ready = driver.execute_script(
                        "return document.readyState === 'complete' && (document.body && document.body.innerText.trim().length > 40);"
                    )
                    if ready:
                        break
                except Exception:
                    pass
                time.sleep(0.3)
            return True
    return False


def _import_selenium():
    try:
        from selenium import webdriver
        from selenium.webdriver.common.action_chains import ActionChains
        from selenium.webdriver.common.by import By
        from selenium.webdriver.common.keys import Keys
        from selenium.webdriver.firefox.options import Options
        from selenium.webdriver.firefox.service import Service
        from selenium.webdriver.support import expected_conditions as EC
        from selenium.webdriver.support.ui import WebDriverWait
    except ImportError as exc:
        raise RuntimeError(
            "Selenium is not installed yet (~10 MB). Install it with:\n"
            "  ./venv/bin/pip install selenium"
        ) from exc
    return webdriver, ActionChains, By, Keys, Options, Service, EC, WebDriverWait


def _is_snap_firefox() -> bool:
    return Path("/snap/firefox/current/usr/lib/firefox/firefox").exists() or Path("/snap/bin/firefox").exists()


def _find_firefox_binary() -> Optional[str]:
    """Return the real Firefox ELF binary (avoiding `/snap/bin/firefox` snap wrapper)."""
    candidates = (
        "/snap/firefox/current/usr/lib/firefox/firefox",
        "/usr/lib/firefox/firefox",
        shutil.which("firefox"),
    )
    for path in candidates:
        if path and Path(path).is_file():
            # Never return the `/snap/bin/firefox` wrapper symlink to `/usr/bin/snap`
            if Path(path).resolve().name == "snap":
                continue
            return str(path)
    return None


def _find_geckodriver() -> Optional[str]:
    """Return a non-setuid geckodriver binary (avoiding `/snap/bin/firefox.geckodriver`)."""
    candidates = (
        "/snap/firefox/current/usr/lib/firefox/geckodriver",
        shutil.which("geckodriver"),
    )
    for path in candidates:
        if path and Path(path).is_file() and Path(path).resolve().name != "snap":
            return str(path)
    return None  # Let Selenium Manager provide standalone geckodriver (~3 MB) automatically


def _default_profile_dir() -> Path:
    if _is_snap_firefox():
        return Path.home() / "snap" / "firefox" / "common" / "geno_profile"
    return Path.home() / ".local" / "share" / "geno" / "browser_profiles" / "firefox"


def _driver_is_alive(driver: Any) -> bool:
    if driver is None:
        return False
    try:
        _ = driver.window_handles
        return True
    except Exception:
        return False


def _get_or_launch_firefox(profile_dir: Optional[str | Path] = None) -> Any:
    """Return the active GENO Firefox WebDriver, launching installed Firefox if needed."""
    global _driver
    if _driver_is_alive(_driver):
        return _driver

    webdriver, _, _, _, Options, Service, _, _ = _import_selenium()

    firefox_bin = _find_firefox_binary()
    if not firefox_bin:
        raise RuntimeError("Firefox is not installed on this system.")

    prof_path = Path(profile_dir).expanduser() if profile_dir else _default_profile_dir()
    prof_path.mkdir(parents=True, exist_ok=True)

    # Clear stale profile lock files if GENO's own profile is no longer running
    for lock_name in ("parent.lock", ".parentlock", "lock"):
        lock_file = prof_path / lock_name
        if lock_file.exists():
            try:
                ps = subprocess.run(
                    ["pgrep", "-f", str(prof_path)],
                    capture_output=True,
                    text=True,
                    timeout=2,
                    check=False,
                )
                if ps.returncode != 0 or not ps.stdout.strip():
                    lock_file.unlink(missing_ok=True)
            except Exception:
                pass

    options = Options()
    options.binary_location = firefox_bin
    options.enable_bidi = True
    # CRITICAL: `-no-remote` + `--new-instance` prevents Firefox from delegating to an
    # already-open personal Firefox window and exiting with status 0!
    options.add_argument("-no-remote")
    options.add_argument("--new-instance")
    options.add_argument("-profile")
    options.add_argument(str(prof_path))

    gecko_path = _find_geckodriver()
    service_env = os.environ.copy()
    service_env["MOZ_NO_REMOTE"] = "1"
    service_kwargs: dict[str, Any] = {"env": service_env}
    if gecko_path:
        service_kwargs["executable_path"] = gecko_path

    # Snap Firefox cannot read /tmp; point geckodriver's profile root into ~/snap/firefox/common/
    if _is_snap_firefox():
        snap_tmp = Path.home() / "snap" / "firefox" / "common" / "geno_tmp"
        snap_tmp.mkdir(parents=True, exist_ok=True)
        service_env["TMPDIR"] = str(snap_tmp)
        os.environ.setdefault("TMPDIR", str(snap_tmp))
        service_kwargs["service_args"] = ["--profile-root", str(snap_tmp)]

    service = Service(**service_kwargs)
    try:
        _driver = webdriver.Firefox(service=service, options=options)
        try:
            _driver.set_page_load_timeout(20)
            _driver.set_script_timeout(20)
        except Exception:
            pass
    except Exception as exc:
        raise RuntimeError(
            f"{exc} — NOTE: Do NOT retry browser again if the user already has a personal "
            f"Firefox window open on screen; switch immediately to screen_gui(action='inspect') "
            f"and screen_gui(action='click_text') to control the visible window."
        ) from exc
    return _driver


def close_firefox() -> str:
    """Explicitly close GENO's managed Firefox browser session."""
    global _driver
    if _driver is None:
        return "Firefox session is not currently open."
    try:
        _driver.quit()
    except Exception:
        pass
    finally:
        _driver = None
    return "Closed GENO's Firefox browser."


def _locate_youtube_video_link(driver: Any, target_lower: str):
    """Smart YouTube video-link resolver (handles SPA render delay & container selectors)."""
    _, _, By, _, _, _, _, _ = _import_selenium()
    want_last = any(tok in target_lower for tok in ("last", "nth-last", "اخر", "آخر"))
    selectors = (
        "ytd-video-renderer a#video-title",
        "ytd-rich-item-renderer a#video-title-link",
        "ytd-grid-video-renderer a#video-title",
        "a#video-title[href*='/watch']",
        "a[href*='/watch?v=']",
    )
    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline:
        for sel in selectors:
            try:
                found = [
                    el
                    for el in driver.find_elements(By.CSS_SELECTOR, sel)
                    if el.is_displayed() and "/watch" in str(el.get_attribute("href") or "")
                ]
                if found:
                    return found[-1] if want_last else found[0]
            except Exception:
                continue
        time.sleep(0.25)
    return None


def _locate_element(driver: Any, element_name: str, *, for_input: bool = False):
    """Find a visible DOM element by CSS selector OR human-readable text/label/placeholder."""
    _, _, By, _, _, _, EC, WebDriverWait = _import_selenium()
    target = element_name.strip()
    target_low = target.lower()

    # Smart YouTube video click helper: never fail on container tags (`ytd-video-renderer`) or click the YT logo (`a`)!
    try:
        cur_url = str(driver.current_url or "").lower()
    except Exception:
        cur_url = ""
    if not for_input and "youtube.com" in cur_url and any(
        hint in target_low
        for hint in (
            "ytd-video-renderer",
            "ytd-grid-video-renderer",
            "ytd-rich-item-renderer",
            "video-title",
            "first video",
            "last video",
            "watch",
        )
    ) or (not for_input and "youtube.com" in cur_url and target_low in ("video", "a")):
        yt_el = _locate_youtube_video_link(driver, target_low)
        if yt_el is not None:
            return yt_el

    if target.startswith("css="):
        return WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, target[4:]))
        )

    if _CSS_HINT_RE.search(target) or re.match(r"^[a-z][a-z0-9-]*$", target_low):
        matches = driver.find_elements(By.CSS_SELECTOR, target)
        for el in matches:
            if el.is_displayed():
                return el
        if matches:
            return matches[0]

    # Case-insensitive XPath matching by aria-label, placeholder, title, name, or visible text
    safe = target.lower().replace("'", "")
    ci = "translate(., 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz')"
    ci_attr = lambda a: f"translate(@{a}, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz')"

    if for_input:
        xpaths = (
            f"//*[(self::input or self::textarea or @contenteditable='true' or @role='textbox' or @role='searchbox') "
            f"and (contains({ci_attr('aria-label')}, '{safe}') or contains({ci_attr('placeholder')}, '{safe}') "
            f"or contains({ci_attr('name')}, '{safe}') or contains({ci_attr('title')}, '{safe}'))]",
        )
    else:
        xpaths = (
            f"//*[(self::button or self::a or @role='button' or @role='link' or @role='tab' or @role='menuitem') "
            f"and (contains({ci}, '{safe}') or contains({ci_attr('aria-label')}, '{safe}') or contains({ci_attr('title')}, '{safe}'))]",
            f"//*[contains({ci}, '{safe}') or contains({ci_attr('aria-label')}, '{safe}')]",
        )

    for xp in xpaths:
        try:
            for el in driver.find_elements(By.XPATH, xp):
                if el.is_displayed():
                    return el
        except Exception:
            continue

    raise RuntimeError(f"Element '{element_name}' not found on page.")


def _wait_page_ready(driver: Any, timeout: float = 10.0) -> None:
    """Wait until the current document finishes loading (`readyState === 'complete'`)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if driver.execute_script("return document.readyState") == "complete":
                return
        except Exception:
            pass
        time.sleep(0.2)


def _read_page_text(driver: Any) -> str:
    _wait_page_ready(driver, timeout=10.0)
    js = """
    const root = document.querySelector('#search, main, [role="main"], article') || document.body;
    if (!root) return '';
    let text = root.innerText || '';
    for (const noise of root.querySelectorAll('footer, [role="contentinfo"]')) {
        const t = (noise.innerText || '').trim();
        if (t) text = text.replace(t, '');
    }
    return text.trim();
    """
    text = ""
    for _ in range(15):
        text = (driver.execute_script(js) or "").strip()
        if text:
            break
        time.sleep(0.3)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text[:MAX_READ_CHARS]


def _explore_page(driver: Any, max_elements: int) -> str:
    js = """
    const limit = arguments[0];
    const selector = [
        'a[href]', 'button', 'input', 'textarea', 'select',
        '[role="button"]', '[role="link"]', '[role="textbox"]',
        '[role="searchbox"]', '[role="tab"]', '[role="menuitem"]',
        '[contenteditable="true"]'
    ].join(',');
    const out = [];
    const seen = new Set();
    const cardContext = (el, labelText) => {
        const card = el.closest(
            'tr, [role="row"], ytd-video-renderer, ytd-rich-item-renderer, ytd-channel-renderer, ' +
            'article, [role="listitem"], .result, .card'
        );
        if (!card) return '';
        let raw = (card.innerText || '').replace(/\\s+/g, ' ').trim();
        if (labelText && labelText.length >= 6) {
            raw = raw.replace(labelText, ' ').replace(/\\s+/g, ' ').trim();
        }
        const meta = raw.slice(0, 80).trim();
        return meta ? ` (meta: "${meta}")` : '';
    };
    const primary = document.querySelector('ytd-page-manager #primary, ytd-page-manager, main, [role="main"], #search');
    const roots = primary ? [primary, document] : [document];
    const visitedEl = new Set();
    for (const root of roots) {
        for (const el of root.querySelectorAll(selector)) {
            if (out.length >= limit) break;
            if (visitedEl.has(el)) continue;
            visitedEl.add(el);
            const rect = el.getBoundingClientRect();
            if (rect.width === 0 || rect.height === 0) continue;
            const style = window.getComputedStyle(el);
            if (style.visibility === 'hidden' || style.display === 'none') continue;
            const role = el.getAttribute('role') || el.tagName.toLowerCase();
            const label = (
                el.getAttribute('aria-label') ||
                el.getAttribute('placeholder') ||
                el.getAttribute('title') ||
                el.innerText ||
                el.value ||
                el.getAttribute('name') ||
                ''
            ).replace(/\\s+/g, ' ').trim().slice(0, 80);
            if (!label) continue;
            let linkTag = '';
            if (el.tagName === 'A') {
                const href = String(el.getAttribute('href') || '');
                if (href.includes('/playlist?list=')) linkTag = ' (playlist)';
                else if (href.includes('/watch?v=') && href.includes('list=')) linkTag = ' (playlist-video)';
                else if (href.includes('/watch?v=')) linkTag = ' (video)';
                else if (href.startsWith('/@') || href.includes('/channel/') || href.includes('/c/')) linkTag = ' (channel)';
            }
            const ctx = cardContext(el, label);
            const key = `[${role}] ${label}${linkTag}${ctx}`;
            if (seen.has(key)) continue;
            seen.add(key);
            out.push(key);
        }
        if (out.length >= limit) break;
    }
    return out;
    """
    elements = driver.execute_script(js, max_elements) or []
    header = f"Page: {driver.title} ({driver.current_url})"
    if not elements:
        return f"{header}\nNo visible interactive elements found."
    return header + "\nAvailable DOM Elements:\n" + "\n".join(elements)


def _resolve_key(Keys: Any, key_name: str) -> Any:
    mapping = {
        "enter": Keys.RETURN,
        "return": Keys.RETURN,
        "escape": Keys.ESCAPE,
        "esc": Keys.ESCAPE,
        "tab": Keys.TAB,
        "backspace": Keys.BACKSPACE,
        "delete": Keys.DELETE,
        "space": Keys.SPACE,
        "arrowdown": Keys.ARROW_DOWN,
        "arrowup": Keys.ARROW_UP,
        "arrowleft": Keys.ARROW_LEFT,
        "arrowright": Keys.ARROW_RIGHT,
        "pagedown": Keys.PAGE_DOWN,
        "pageup": Keys.PAGE_UP,
    }
    return mapping.get(key_name.strip().lower(), key_name)


def _execute_action(
    driver: Any,
    action: str,
    element_name: str = "",
    text_data: str = "",
    tab_index: Optional[int] = None,
    max_elements: int = 80,
) -> tuple[bool, str]:
    _, ActionChains, _, Keys, _, _, _, _ = _import_selenium()
    action = action.strip().lower()

    if action == "list_tabs":
        original = driver.current_window_handle
        lines: list[str] = []
        for idx, handle in enumerate(driver.window_handles):
            driver.switch_to.window(handle)
            lines.append(f"[{idx}] {driver.title or '(untitled)'} — {driver.current_url}")
        driver.switch_to.window(original)
        return True, "Open Firefox Tabs:\n" + "\n".join(lines)

    if action == "switch_tab":
        handles = driver.window_handles
        if tab_index is not None and 0 <= tab_index < len(handles):
            driver.switch_to.window(handles[tab_index])
            return True, f"Switched to tab [{tab_index}]: {driver.title} ({driver.current_url})"
        query = text_data.strip().lower()
        if query:
            for idx, handle in enumerate(handles):
                driver.switch_to.window(handle)
                if query in (driver.title or "").lower() or query in (driver.current_url or "").lower():
                    return True, f"Switched to tab [{idx}]: {driver.title} ({driver.current_url})"
        return False, "Error: Specify a valid 'tab_index' or matching 'text_data' for 'switch_tab'."

    if action == "new_tab":
        driver.switch_to.new_window("tab")
        if text_data.strip():
            url = text_data.strip()
            if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
                url = "https://" + url
            driver.get(url)
            return True, f"Opened new tab at {driver.current_url} ({driver.title})"
        return True, "Opened a new blank tab."

    if action == "close_tab":
        handles = driver.window_handles
        if tab_index is not None and 0 <= tab_index < len(handles):
            driver.switch_to.window(handles[tab_index])
        closed_url = driver.current_url
        driver.close()
        remaining = driver.window_handles
        if remaining:
            driver.switch_to.window(remaining[-1])
        return True, f"Closed tab ({closed_url})."

    if action in {"navigate", "goto"}:
        if not text_data.strip():
            return False, "Error: 'text_data' (URL) is required for 'navigate'."
        url = text_data.strip()
        if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
            url = "https://" + url
        driver.get(url)
        if not _wait_for_human_captcha(driver):
            close_firefox()
            return False, f"Blocked: CAPTCHA was not solved within {int(DEFAULT_CAPTCHA_TIMEOUT)}s; closed Firefox."
        parked_low = f"{driver.current_url} {driver.title}".lower()
        parked_note = (
            " [NOTE: This domain is parked / for sale — NOT the real official website! "
            "Use web_search to find the official URL (e.g. .net/.org/.io/.eg) instead of guessing.]"
            if any(tok in parked_low for tok in ("forsale.godaddy.com", "is for sale", "sedo.com", "afternic.com", "dan.com", "hugedomains.com"))
            else ""
        )
        return True, f"Navigated to {driver.current_url} ({driver.title}){parked_note}"

    if action == "explore":
        raw_target = text_data.strip()
        if raw_target and re.match(r"^(?:https?://|www\.)", raw_target, re.IGNORECASE):
            nav_url = raw_target if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw_target) else ("https://" + raw_target)
            cur_u = (getattr(driver, "current_url", "") or "").strip()
            if nav_url.rstrip("/") != cur_u.rstrip("/"):
                driver.get(nav_url)
                if not _wait_for_human_captcha(driver):
                    close_firefox()
                    return False, f"Blocked: CAPTCHA was not solved within {int(DEFAULT_CAPTCHA_TIMEOUT)}s; closed Firefox."
                _wait_page_ready(driver, timeout=10.0)
        eff_max = max(35, min(int(max_elements or 80), 150))
        return True, _explore_page(driver, eff_max)

    if action in {"click", "click_text"}:
        target_el = element_name.strip() or text_data.strip()
        if not target_el:
            return False, "Error: 'element_name' is required for 'click'."
        element_name = target_el
        el = _locate_element(driver, element_name, for_input=False)
        el.click()
        return True, f"Clicked '{element_name}'."

    if action in {"type", "fill"}:
        if text_data == "":
            return False, "Error: 'text_data' is required for 'type'."
        if not element_name.strip():
            ActionChains(driver).send_keys(text_data).perform()
            return True, f"Typed '{text_data}' into the currently focused element."
        el = _locate_element(driver, element_name, for_input=True)
        el.click()
        try:
            el.clear()
        except Exception:
            pass
        el.send_keys(text_data)
        return True, f"Typed '{text_data}' into '{element_name}'."

    if action == "press_key":
        if not text_data.strip():
            return False, "Error: 'text_data' (key name) is required for 'press_key'."
        key_val = _resolve_key(Keys, text_data)
        is_enter = text_data.strip().lower() in {"enter", "return"}
        url_before = driver.current_url if is_enter else ""
        has_form = False
        if is_enter:
            try:
                has_form = bool(driver.execute_script("return Boolean(document.activeElement && document.activeElement.form);"))
            except Exception:
                has_form = False

        ActionChains(driver).send_keys(key_val).perform()

        if is_enter:
            # Wait briefly to see if RETURN already started navigating; if not, submit the parent form
            time.sleep(0.5)
            if has_form and driver.current_url == url_before:
                try:
                    driver.execute_script(
                        "const el = document.activeElement;"
                        "if (el && el.form) { el.form.submit(); }"
                    )
                except Exception:
                    pass

            # Wait for the new page URL to actually arrive (up to 10s) and finish loading
            if has_form:
                nav_deadline = time.monotonic() + 10.0
                while time.monotonic() < nav_deadline:
                    try:
                        if driver.current_url != url_before:
                            break
                    except Exception:
                        pass
                    time.sleep(0.2)

            _wait_page_ready(driver, timeout=10.0)
            time.sleep(0.5)
            if not _wait_for_human_captcha(driver):
                close_firefox()
                return False, f"Blocked: CAPTCHA was not solved within {int(DEFAULT_CAPTCHA_TIMEOUT)}s; closed Firefox."
        return True, f"Pressed key '{text_data.strip()}'."

    if action == "read":
        if not _wait_for_human_captcha(driver):
            close_firefox()
            return False, f"Blocked: CAPTCHA was not solved within {int(DEFAULT_CAPTCHA_TIMEOUT)}s; closed Firefox."
        if element_name.strip():
            el = _locate_element(driver, element_name, for_input=False)
            content = (el.text or "").strip()
            if not content:
                return False, f"Element '{element_name}' has no readable text."
            return True, f"Content of '{element_name}':\n{content[:MAX_READ_CHARS]}"
        body = _read_page_text(driver)
        return True, f"Page: {driver.title} ({driver.current_url})\n{body}"

    if action == "scroll":
        direction = (text_data or "down").strip().lower()
        if direction == "up":
            driver.execute_script("window.scrollBy(0, -600)")
        elif direction == "top":
            driver.execute_script("window.scrollTo(0, 0)")
        elif direction == "bottom":
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight)")
        else:
            driver.execute_script("window.scrollBy(0, 600)")
        return True, f"Scrolled {direction}."

    if action == "back":
        driver.back()
        return True, f"Navigated back to {driver.current_url}"

    if action == "forward":
        driver.forward()
        return True, f"Navigated forward to {driver.current_url}"

    if action == "reload":
        driver.refresh()
        return True, f"Reloaded {driver.current_url}"

    if action in {"open", "launch"}:
        if text_data.strip():
            url = text_data.strip()
            if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
                url = "https://" + url
            driver.get(url)
        return True, f"Opened Firefox ({driver.title or driver.current_url})."

    return False, f"Error: Unknown action '{action}'."


def _first_step_str(step: dict[str, Any], keys: tuple[str, ...]) -> str:
    for k in keys:
        val = step.get(k)
        if val is not None and str(val).strip():
            return str(val)
    return ""


def firefox_controller(
    action: str,
    element_name: str = "",
    text_data: str = "",
    url: str = "",
    steps: Optional[list[dict[str, Any]] | str] = None,
    tab_index: Optional[int] = None,
    profile_dir: Optional[str | Path] = None,
    delay: float = 0.2,
    stop_on_error: bool = True,
    max_elements: int = 80,
) -> str:
    """Control Ubuntu's installed Firefox browser via Selenium 4 + WebDriver BiDi."""
    act = action.strip().lower()
    if not text_data and url:
        text_data = url
    if act == "close_browser":
        return close_firefox()

    try:
        driver = _get_or_launch_firefox(profile_dir=profile_dir)

        if act == "sequence":
            if isinstance(steps, str):
                try:
                    steps = json.loads(steps)
                except json.JSONDecodeError:
                    try:
                        import ast as _ast

                        steps = _ast.literal_eval(steps)
                    except Exception as exc:
                        return f"Error: Invalid JSON for 'steps': {exc}"
            if not isinstance(steps, list) or not steps:
                return "Error: 'steps' must be a non-empty list of step dicts for 'sequence'."

            results: list[str] = []
            total = len(steps)
            for idx, step in enumerate(steps, start=1):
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

                ok, msg = _execute_action(
                    driver,
                    action=step_action,
                    element_name=_first_step_str(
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
                    ),
                    text_data=_first_step_str(
                        step, ("text_data", "key", "keys", "shortcut", "text", "url", "value", "direction")
                    ),
                    tab_index=step.get("tab_index"),
                    max_elements=max_elements,
                )
                results.append(f"Step {idx}/{total}: {msg}")
                if not ok and stop_on_error:
                    break
                if idx < total and delay > 0:
                    time.sleep(delay)

            return "\n".join(results)

        _, msg = _execute_action(
            driver,
            action=act,
            element_name=element_name,
            text_data=text_data,
            tab_index=tab_index,
            max_elements=max_elements,
        )
        return msg
    except Exception as exc:
        return f"Failed to execute '{act}' on Firefox: {exc}"


if __name__ == "__main__":
    # Opens Ubuntu's installed Firefox with GENO's persistent profile and searches Google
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

    print("--- Running Firefox Gold Price Search Test ---")
    print(firefox_controller("sequence", steps=search_steps))
    print("--- Test Complete ---")
