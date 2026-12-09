"""TOOL: web_search

Local Google Search & webpage reader powered by the user's **OS default web
browser** (auto-detected via `xdg-settings` / `xdg-mime`), supporting BOTH:
    - Chromium-family default browsers (Google Chrome, Chromium, Brave, Edge,
      Vivaldi, Opera) via Playwright CDP with GENO's persistent profile.
    - Mozilla Firefox default browser via Selenium with GENO's persistent profile.

What it extracts from Google Search:
    - Google AI Overview (Gemini summary / "نظرة عامة بالذكاء الاصطناعي") if shown.
    - Featured Snippet / Direct Answer Box / Knowledge Card.
    - Top organic search results (title, URL, snippet).
    * If Google ever shows a CAPTCHA / anti-bot verification page, the tool stops
      immediately and lets you complete it in the visible browser window.

Supported actions:
    - search          : Search Google in the default browser and extract
                        Google AI Overview (Gemini) + Direct Answer + Top Results.
    - fetch           : Open any URL in the default browser (full JS rendering)
                        and extract clean readable main text.
    - search_and_read : Run `search` and also fetch the top organic result's text.
"""

from __future__ import annotations

import re
import time
import urllib.parse
from contextlib import contextmanager
from typing import Any, Iterator

from playwright.sync_api import Page, sync_playwright

try:
    from .browser import resolve_browser_target
    from .browser_chromium import (
        DEFAULT_CAPTCHA_TIMEOUT,
        _ensure_cdp_port,
        _wait_for_human_captcha as _chromium_wait_captcha,
    )
    from .browser_firefox import (
        _get_or_launch_firefox,
        _wait_for_human_captcha as _firefox_wait_captcha,
    )
except ImportError:
    from browser import resolve_browser_target  # type: ignore[no-redef]
    from browser_chromium import (  # type: ignore[no-redef]
        DEFAULT_CAPTCHA_TIMEOUT,
        _ensure_cdp_port,
        _wait_for_human_captcha as _chromium_wait_captcha,
    )
    from browser_firefox import (  # type: ignore[no-redef]
        _get_or_launch_firefox,
        _wait_for_human_captcha as _firefox_wait_captcha,
    )

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")

_GOOGLE_RESULTS_JS = """(maxResults) => {
    const clean = (s) => (s || '').replace(/\\s+/g, ' ').trim();

    // 1. Google AI Overview (Gemini summary)
    let aiOverview = '';
    const aiMarkers = ['AI Overview', 'نظرة عامة بالذكاء الاصطناعي', 'ملخص الذكاء الاصطناعي'];
    const aiRoot =
        document.querySelector('[data-subtree="aimc"]') ||
        document.querySelector('div[data-mcpr]') ||
        document.querySelector('[data-attrid="AIOverview"]');
    if (aiRoot && (aiRoot.innerText || '').trim().length > 30) {
        aiOverview = (aiRoot.innerText || '').trim();
    } else {
        for (const el of document.querySelectorAll('h1, h2, div[role="heading"], span')) {
            const t = clean(el.innerText);
            if (aiMarkers.some(m => t === m || t.startsWith(m))) {
                const box = el.closest('div[data-hveid], section, div[jscontroller]') || el.parentElement;
                if (box && (box.innerText || '').trim().length > 40) {
                    aiOverview = (box.innerText || '').trim();
                    break;
                }
            }
        }
    }

    // 2. Featured Snippet / Direct Answer Box
    let answerBox = '';
    const answerSelectors = [
        '[data-attrid="wa:/description"]',
        '.xpdopen .hgKElc',
        '.IZ6rdc',
        '.LGOjhe',
        '[data-tts="answers"]',
        '.kp-wholepage .kno-rdesc',
        '#search .xpdopen'
    ];
    for (const sel of answerSelectors) {
        const el = document.querySelector(sel);
        if (el) {
            const txt = (el.innerText || '').trim();
            if (txt && txt.length > 10 && txt !== aiOverview) {
                answerBox = txt;
                break;
            }
        }
    }

    // 3. Organic results inside #search (unwrap /url & extract real URL from <cite> for Google's encrypted /goto?url=CAES... links)
    const parseCiteUrl = (rawCite) => {
        const c = (rawCite || '').trim();
        if (!c || !/^https?:\\/\\//i.test(c)) return '';
        const parts = c.split(/\\s*[›>]\\s*/).map(p => p.trim()).filter(Boolean);
        if (!parts.length) return '';
        const base = parts[0].replace(/\\/+$/, '');
        const segs = [];
        for (let i = 1; i < parts.length; i++) {
            const p = parts[i];
            if (!p || p.includes('...') || p.includes('…') || /\\s/.test(p)) break;
            segs.push(p);
        }
        return segs.length ? (base + '/' + segs.join('/')) : base;
    };
    const results = [];
    const seen = new Set();
    const searchRoot = document.querySelector('#search') || document.body;
    for (const a of searchRoot.querySelectorAll('a[href]')) {
        const h3 = a.querySelector('h3');
        if (!h3) continue;
        const title = clean(h3.innerText);
        let url = a.href || '';
        if (!title || !url || url.startsWith('javascript:')) continue;
        const card = a.closest('div.MjjYud, div.g, div[data-hveid]') || a.parentElement;
        const citeEl = a.querySelector('cite') || (card && card.querySelector('cite'));
        const citeUrl = parseCiteUrl(citeEl ? citeEl.innerText : '');
        try {
            const uo = new URL(url);
            const h = uo.hostname.toLowerCase();
            if (h.includes('googleadservices.com')) continue;
            if ((h === 'www.google.com' || h === 'google.com') && uo.pathname.startsWith('/aclk')) {
                continue;
            }
            if ((h === 'www.google.com' || h === 'google.com') && (uo.pathname === '/url' || uo.pathname === '/goto')) {
                const target = uo.searchParams.get('url') || uo.searchParams.get('q') || '';
                if (target.startsWith('http://') || target.startsWith('https://')) {
                    url = target;
                } else if (citeUrl) {
                    url = citeUrl;
                } else {
                    continue;
                }
            }
        } catch (e) {}
        if (seen.has(url)) continue;
        seen.add(url);

        let snippet = '';
        if (card) {
            const snipEl = card.querySelector('.VwiC3b, [data-sncf], .lEBKkf, span[style*="-webkit-line-clamp"]');
            snippet = clean(snipEl ? snipEl.innerText : '');
        }
        results.push({ title, url, snippet });
        if (results.length >= maxResults) break;
    }

    return { aiOverview, answerBox, results };
}"""

_CLEAN_PAGE_TEXT_JS = """() => {
    const root = document.querySelector('main, [role="main"], article') || document.body;
    if (!root) return '';
    let text = root.innerText || '';
    for (const noise of root.querySelectorAll('footer, nav, [role="contentinfo"]')) {
        const t = (noise.innerText || '').trim();
        if (t) text = text.replace(t, '');
    }
    return text.trim();
}"""


@contextmanager
def _open_geno_chromium_page(
    app_name: str, *, port: int = 9222, keep_tab: bool = True
) -> Iterator[Page]:
    """Attach to GENO's visible persistent Chromium-family browser and yield a tab."""
    cdp_port, err = _ensure_cdp_port(app_name, port=port)
    if cdp_port is None:
        raise RuntimeError(err or f"Could not connect to local {app_name} browser.")

    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp(f"http://127.0.0.1:{cdp_port}", timeout=15000)
        ctx = browser.contexts[0] if browser.contexts else browser.new_context()
        page = ctx.new_page()
        page.set_default_timeout(20000)
        page.set_default_navigation_timeout(20000)
        page.bring_to_front()
        try:
            yield page
        finally:
            if not keep_tab:
                try:
                    page.close()
                except Exception:
                    pass
            try:
                browser.close()
            except Exception:
                pass


def _extract_google_results_chromium(page: Page, max_results: int) -> dict[str, Any]:
    return page.evaluate(_GOOGLE_RESULTS_JS, max_results) or {
        "aiOverview": "",
        "answerBox": "",
        "results": [],
    }


def _extract_clean_page_text_chromium(page: Page, max_chars: int) -> tuple[str, str]:
    text = (page.evaluate(_CLEAN_PAGE_TEXT_JS) or "").strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return (page.title() or "").strip(), text[:max_chars]


def _extract_google_results_firefox(driver: Any, max_results: int) -> dict[str, Any]:
    wrapped = f"return ({_GOOGLE_RESULTS_JS})(arguments[0]);"
    return driver.execute_script(wrapped, max_results) or {
        "aiOverview": "",
        "answerBox": "",
        "results": [],
    }


def _extract_clean_page_text_firefox(driver: Any, max_chars: int) -> tuple[str, str]:
    wrapped = f"return ({_CLEAN_PAGE_TEXT_JS})();"
    text = (driver.execute_script(wrapped) or "").strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return (driver.title or "").strip(), text[:max_chars]


def _unwrap_google_url(raw_url: str) -> str:
    """Unwrap Google `/url?url=...` or `/url?q=...` wrappers; return `""` for opaque ad/tracking redirects."""
    u = (raw_url or "").strip()
    if not u:
        return ""
    try:
        parsed = urllib.parse.urlparse(u)
        host = (parsed.hostname or "").lower()
        if "googleadservices.com" in host:
            return ""
        if host in ("google.com", "www.google.com"):
            if parsed.path.startswith("/aclk"):
                return ""
            if parsed.path in ("/url", "/goto"):
                qs = urllib.parse.parse_qs(parsed.query)
                for key in ("url", "q"):
                    vals = qs.get(key) or []
                    if vals and vals[0].startswith(("http://", "https://")):
                        return vals[0]
                return ""
    except Exception:
        pass
    return u


def _format_google_output(query: str, data: dict[str, Any], max_chars: int) -> str:
    sections: list[str] = [f"Google Search Results for '{query}':"]

    # Always put Top Results (with clean unwrapped URLs) FIRST so truncation never cuts off official website URLs!
    raw_results = data.get("results") or []
    results = []
    seen_urls: set[str] = set()
    for item in raw_results:
        clean_u = _unwrap_google_url(str(item.get("url") or ""))
        if not clean_u or clean_u in seen_urls:
            continue
        seen_urls.add(clean_u)
        results.append({**item, "url": clean_u})
    if results:
        lines = ["\n=== Top Results ==="]
        for idx, item in enumerate(results, start=1):
            lines.append(f"{idx}. {item['title']}")
            lines.append(f"   URL: {item['url']}")
            if item.get("snippet"):
                lines.append(f"   Snippet: {item['snippet'][:220]}")
        sections.append("\n".join(lines))

    answer_box = (data.get("answerBox") or "").strip()
    if answer_box:
        answer_box = re.sub(r"\n{3,}", "\n\n", answer_box)
        sections.append(f"\n=== Direct Answer ===\n{answer_box[:800]}")

    ai_overview = (data.get("aiOverview") or "").strip()
    if ai_overview:
        ai_overview = re.sub(r"\n{3,}", "\n\n", ai_overview)
        sections.append(f"\n=== Google AI Overview (Gemini) ===\n{ai_overview[:max(1000, max_chars // 2)]}")

    if not ai_overview and not answer_box and not results:
        return f"No search results found for '{query}'."

    return "\n".join(sections)[:max_chars]


def _search_via_firefox(
    *,
    act: str,
    query: str,
    url: str,
    is_arabic: bool,
    max_results: int,
    max_chars: int,
    keep_tab: bool,
    captcha_timeout: float,
    timeout: int,
) -> str:
    driver = _get_or_launch_firefox()
    eff_t = max(5, int(timeout))
    driver.set_page_load_timeout(eff_t)
    try:
        driver.set_script_timeout(eff_t)
    except Exception:
        pass

    orig_handles = list(driver.window_handles)
    new_handle = None
    try:
        driver.switch_to.new_window("tab")
        new_handle = driver.current_window_handle
    except Exception:
        new_handle = driver.current_window_handle

    try:
        if act == "fetch":
            target = url.strip()
            if not re.match(r"^https?://", target, re.IGNORECASE):
                target = "https://" + target
            driver.get(target)
            if not _firefox_wait_captcha(driver, timeout=captcha_timeout):
                return f"Blocked: CAPTCHA was not solved within {int(captcha_timeout)}s."
            time.sleep(0.8)
            title, text = _extract_clean_page_text_firefox(driver, max_chars=max_chars)
            if not text:
                return f"Fetched '{driver.current_url}', but no readable text was found."
            return f"Title: {title}\nURL: {driver.current_url}\n\n{text}"

        hl = "ar" if is_arabic else "en"
        search_url = (
            "https://www.google.com/search?"
            + urllib.parse.urlencode({"q": query.strip(), "hl": hl})
        )
        driver.get(search_url)
        if not _firefox_wait_captcha(driver, timeout=captcha_timeout):
            return f"Blocked: CAPTCHA was not solved within {int(captcha_timeout)}s."

        time.sleep(2.0)
        data = _extract_google_results_firefox(driver, max_results=max_results)
        output = _format_google_output(query.strip(), data, max_chars=max_chars)

        if act == "search" or not data.get("results"):
            return output

        top_url = data["results"][0]["url"]
        try:
            driver.get(top_url)
            time.sleep(0.8)
            title, text = _extract_clean_page_text_firefox(driver, max_chars=max_chars // 2)
            if text:
                output += f"\n\n--- Top Result Page ({title}) ---\n{text}"
        except Exception as exc:
            output += f"\n\n(Could not read top result page: {exc})"
        return output
    finally:
        if not keep_tab and new_handle and len(orig_handles) > 0:
            try:
                driver.close()
                driver.switch_to.window(orig_handles[-1])
            except Exception:
                pass


def web_search(
    action: str = "search",
    query: str = "",
    url: str = "",
    browser: str = "default",
    max_results: int = 5,
    max_chars: int = 4000,
    keep_tab: bool = False,
    captcha_timeout: float = DEFAULT_CAPTCHA_TIMEOUT,
    port: int = 9222,
    timeout: int = 20,
) -> str:
    """Search Google (with Gemini AI Overview) or fetch a page in the user's default browser."""
    act = action.strip().lower()
    if act not in {"search", "fetch", "search_and_read"}:
        return "Error: Unknown action. Valid actions: search, fetch, search_and_read."

    if act == "fetch" and not url.strip():
        return "Error: 'url' is required for action='fetch'."
    if act in {"search", "search_and_read"} and not query.strip():
        return f"Error: 'query' is required for action='{act}'."

    is_arabic = bool(_ARABIC_RE.search(query))
    engine, app_name = resolve_browser_target(browser)

    try:
        if engine == "firefox":
            return _search_via_firefox(
                act=act,
                query=query,
                url=url,
                is_arabic=is_arabic,
                max_results=max_results,
                max_chars=max_chars,
                keep_tab=keep_tab,
                captcha_timeout=captcha_timeout,
                timeout=timeout,
            )

        with _open_geno_chromium_page(app_name, port=port, keep_tab=keep_tab) as page:
            timeout_ms = timeout * 1000

            if act == "fetch":
                target = url.strip()
                if not re.match(r"^https?://", target, re.IGNORECASE):
                    target = "https://" + target
                page.goto(target, wait_until="domcontentloaded", timeout=timeout_ms)
                if not _chromium_wait_captcha(page, timeout=captcha_timeout):
                    try:
                        page.close()
                    except Exception:
                        pass
                    return f"Blocked: CAPTCHA was not solved within {int(captcha_timeout)}s; closed tab."
                page.wait_for_timeout(800)
                title, text = _extract_clean_page_text_chromium(page, max_chars=max_chars)
                if not text:
                    return f"Fetched '{page.url}', but no readable text was found."
                return f"Title: {title}\nURL: {page.url}\n\n{text}"

            hl = "ar" if is_arabic else "en"
            search_url = (
                "https://www.google.com/search?"
                + urllib.parse.urlencode({"q": query.strip(), "hl": hl})
            )
            page.goto(search_url, wait_until="domcontentloaded", timeout=timeout_ms)

            if not _chromium_wait_captcha(page, timeout=captcha_timeout):
                try:
                    page.close()
                except Exception:
                    pass
                return f"Blocked: CAPTCHA was not solved within {int(captcha_timeout)}s; closed tab."

            try:
                page.wait_for_selector("#search", timeout=min(6000, timeout_ms))
            except Exception:
                pass
            page.wait_for_timeout(1800)

            data = _extract_google_results_chromium(page, max_results=max_results)
            output = _format_google_output(query.strip(), data, max_chars=max_chars)

            if act == "search" or not data.get("results"):
                return output

            top_url = data["results"][0]["url"]
            try:
                page.goto(top_url, wait_until="domcontentloaded", timeout=timeout_ms)
                page.wait_for_timeout(800)
                title, text = _extract_clean_page_text_chromium(page, max_chars=max_chars // 2)
                if text:
                    output += f"\n\n--- Top Result Page ({title}) ---\n{text}"
            except Exception as exc:
                output += f"\n\n(Could not read top result page: {exc})"
            return output

    except Exception as exc:
        return f"Error: Default browser ({app_name}) search failed: {exc}"


if __name__ == "__main__":
    import sys

    print("=== Running web_search formatting self-test ===")
    sample = {
        "aiOverview": "نظرة عامة بالذكاء الاصطناعي\nسعر جرام الذهب عيار 21 اليوم حوالي 3750 جنيهاً.",
        "answerBox": "عيار 21: 3750 ج.م",
        "results": [
            {
                "title": "أسعار الذهب اليوم في مصر",
                "url": "https://example.com/gold",
                "snippet": "تحديث لحظي لأسعار الذهب عيار 24 و21 و18.",
            }
        ],
    }
    formatted = _format_google_output("اسعار الذهب اليوم في مصر", sample, max_chars=4000)
    assert "Google AI Overview (Gemini)" in formatted and "3750" in formatted, formatted
    assert "Direct Answer" in formatted and "Top Results" in formatted, formatted
    print("[PASS] Output formatting (Google AI Overview + Direct Answer + Top Results)")

    if "--live" in sys.argv:
        print("\n=== Running live Google Search in OS default browser ===")
        print(web_search("search", query="اسعار الذهب اليوم في مصر", max_results=5))
    else:
        print("=== Self-test passed! Run with `--live` to test in OS default browser ===")
