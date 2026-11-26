"""TOOL: web_search

Local Google Search & page reader powered by GENO's dedicated persistent Google
Chrome window (visible to the user, NOT headless) via Playwright CDP.
Shares the exact same persistent profile (`~/.local/share/geno/browser_profiles/chrome`)
as `web_app_controller`: sign in to your Google account ONCE and both tools stay
signed in permanently — unlocking Google AI Overview (Gemini) reliably!

What it extracts from Google Search:
    - Google AI Overview (Gemini summary / "نظرة عامة بالذكاء الاصطناعي") if shown.
    - Featured Snippet / Direct Answer Box / Knowledge Card.
    - Top organic search results (title, URL, snippet).
    * If Google ever shows a CAPTCHA / anti-bot verification page, the tool stops
      immediately and lets you complete it in the visible Chrome window.

Supported actions:
    - search          : Search Google in GENO's visible Chrome and extract
                        Google AI Overview (Gemini) + Direct Answer + Top Results.
    - fetch           : Open any URL in GENO's Chrome (full JS rendering) and
                        extract clean readable main text.
    - search_and_read : Run `search` and also fetch the top organic result's text.

Parameters:
    action      (str)  : `"search"`, `"fetch"`, or `"search_and_read"`.
    query       (str)  : Search query (Arabic or English).
    url         (str)  : Target URL (for `action="fetch"`).
    max_results (int)  : Max organic results to return (default: 5).
    max_chars   (int)  : Max characters returned (default: 4000).
    keep_tab    (bool) : Keep the search/result tab open in front of the user (default: True).
    port        (int)  : CDP port for GENO's Chrome instance (default: 9222).
    timeout     (int)  : Page load timeout in seconds (default: 20).

Returns:
    str : Structured text with Google AI Overview (Gemini), Direct Answer,
          Top Results, or extracted page content — or `"Error: ..."` / `"Blocked: ..."`.
"""

from __future__ import annotations

import re
import urllib.parse
from contextlib import contextmanager
from typing import Any, Iterator

from playwright.sync_api import Page, sync_playwright

try:
    from .web_app_controller import (
        DEFAULT_CAPTCHA_TIMEOUT,
        _ensure_cdp_port,
        _wait_for_human_captcha,
    )
except ImportError:
    from web_app_controller import (  # type: ignore[no-redef]
        DEFAULT_CAPTCHA_TIMEOUT,
        _ensure_cdp_port,
        _wait_for_human_captcha,
    )

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


@contextmanager
def _open_geno_chrome_page(*, port: int = 9222, keep_tab: bool = True) -> Iterator[Page]:
    """Attach to GENO's visible persistent Chrome (launching it if closed) and yield a tab."""
    cdp_port, err = _ensure_cdp_port("chrome", port=port)
    if cdp_port is None:
        raise RuntimeError(err or "Could not connect to local Google Chrome.")

    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp(f"http://127.0.0.1:{cdp_port}")
        ctx = browser.contexts[0] if browser.contexts else browser.new_context()
        page = ctx.new_page()
        page.bring_to_front()
        try:
            yield page
        finally:
            if not keep_tab:
                try:
                    page.close()
                except Exception:
                    pass
            # Disconnects CDP client only; keeps GENO's visible Chrome window open
            browser.close()


def _extract_google_results(page: Page, max_results: int) -> dict[str, Any]:
    """Extract Google AI Overview (Gemini), Direct Answer Box, and Top Organic Results."""
    js = """(maxResults) => {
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

        // 3. Organic results inside #search
        const results = [];
        const seen = new Set();
        const searchRoot = document.querySelector('#search') || document.body;
        for (const a of searchRoot.querySelectorAll('a[href]')) {
            const h3 = a.querySelector('h3');
            if (!h3) continue;
            const title = clean(h3.innerText);
            const url = a.href || '';
            if (!title || !url || url.startsWith('javascript:') || seen.has(url)) continue;
            seen.add(url);

            const card = a.closest('div.MjjYud, div.g, div[data-hveid]') || a.parentElement;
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
    return page.evaluate(js, max_results) or {"aiOverview": "", "answerBox": "", "results": []}


def _extract_clean_page_text(page: Page, max_chars: int) -> tuple[str, str]:
    js = """() => {
        const root = document.querySelector('main, [role="main"], article') || document.body;
        if (!root) return '';
        let text = root.innerText || '';
        for (const noise of root.querySelectorAll('footer, nav, [role="contentinfo"]')) {
            const t = (noise.innerText || '').trim();
            if (t) text = text.replace(t, '');
        }
        return text.trim();
    }"""
    text = (page.evaluate(js) or "").strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return (page.title() or "").strip(), text[:max_chars]


def _format_google_output(query: str, data: dict[str, Any], max_chars: int) -> str:
    sections: list[str] = [f"Google Search Results for '{query}':"]

    ai_overview = (data.get("aiOverview") or "").strip()
    if ai_overview:
        ai_overview = re.sub(r"\n{3,}", "\n\n", ai_overview)
        sections.append(f"\n=== Google AI Overview (Gemini) ===\n{ai_overview[:max_chars // 2]}")

    answer_box = (data.get("answerBox") or "").strip()
    if answer_box:
        answer_box = re.sub(r"\n{3,}", "\n\n", answer_box)
        sections.append(f"\n=== Direct Answer ===\n{answer_box[:1000]}")

    results = data.get("results") or []
    if results:
        lines = ["\n=== Top Results ==="]
        for idx, item in enumerate(results, start=1):
            lines.append(f"{idx}. {item['title']}")
            lines.append(f"   URL: {item['url']}")
            if item.get("snippet"):
                lines.append(f"   Snippet: {item['snippet']}")
        sections.append("\n".join(lines))

    if not ai_overview and not answer_box and not results:
        return f"No search results found for '{query}'."

    return "\n".join(sections)[:max_chars]


def web_search(
    action: str = "search",
    query: str = "",
    url: str = "",
    max_results: int = 5,
    max_chars: int = 4000,
    keep_tab: bool = True,
    captcha_timeout: float = DEFAULT_CAPTCHA_TIMEOUT,
    port: int = 9222,
    timeout: int = 20,
) -> str:
    """Search Google (with Gemini AI Overview) or fetch a page in GENO's visible Chrome."""
    act = action.strip().lower()
    if act not in {"search", "fetch", "search_and_read"}:
        return "Error: Unknown action. Valid actions: search, fetch, search_and_read."

    if act == "fetch" and not url.strip():
        return "Error: 'url' is required for action='fetch'."
    if act in {"search", "search_and_read"} and not query.strip():
        return f"Error: 'query' is required for action='{act}'."

    is_arabic = bool(_ARABIC_RE.search(query))

    try:
        with _open_geno_chrome_page(port=port, keep_tab=keep_tab) as page:
            timeout_ms = timeout * 1000

            if act == "fetch":
                target = url.strip()
                if not re.match(r"^https?://", target, re.IGNORECASE):
                    target = "https://" + target
                page.goto(target, wait_until="domcontentloaded", timeout=timeout_ms)
                if not _wait_for_human_captcha(page, timeout=captcha_timeout):
                    try:
                        page.close()
                    except Exception:
                        pass
                    return f"Blocked: CAPTCHA was not solved within {int(captcha_timeout)}s; closed tab."
                page.wait_for_timeout(800)
                title, text = _extract_clean_page_text(page, max_chars=max_chars)
                if not text:
                    return f"Fetched '{page.url}', but no readable text was found."
                return f"Title: {title}\nURL: {page.url}\n\n{text}"

            hl = "ar" if is_arabic else "en"
            search_url = (
                "https://www.google.com/search?"
                + urllib.parse.urlencode({"q": query.strip(), "hl": hl})
            )
            page.goto(search_url, wait_until="domcontentloaded", timeout=timeout_ms)

            if not _wait_for_human_captcha(page, timeout=captcha_timeout):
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

            data = _extract_google_results(page, max_results=max_results)
            output = _format_google_output(query.strip(), data, max_chars=max_chars)

            if act == "search" or not data.get("results"):
                return output

            top_url = data["results"][0]["url"]
            try:
                page.goto(top_url, wait_until="domcontentloaded", timeout=timeout_ms)
                page.wait_for_timeout(800)
                title, text = _extract_clean_page_text(page, max_chars=max_chars // 2)
                if text:
                    output += f"\n\n--- Top Result Page ({title}) ---\n{text}"
            except Exception as exc:
                output += f"\n\n(Could not read top result page: {exc})"
            return output

    except Exception as exc:
        return f"Error: Google Chrome search failed: {exc}"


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
        print("\n=== Running live Google Search in GENO's visible Chrome ===")
        print(web_search("search", query="اسعار الذهب اليوم في مصر", max_results=5))
    else:
        print("=== Self-test passed! Run with `--live` to test in GENO's visible Chrome ===")
