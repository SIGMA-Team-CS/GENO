"""Comprehensive automated regression suite for GENO core, Agent Team, STT, OCR, and Tools.

Compatible with both `pytest` and Python's built-in `unittest`:
    PYTHONPATH=src ./venv/bin/python -m unittest tests/test_geno_core_suite.py -v
    PYTHONPATH=src pytest tests/test_geno_core_suite.py -v
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from agent.langchain_agent import _clean_spoken_reply, _infer_reply_language
from agent.team_graph import SPECIALIST_TOOL_NAMES, classify_route, resolve_team_models
from agent.tools import get_langchain_tools
from audio.audio_convert import post_process_text
from config import LLMConfig
from tools.reminders import _resolve_due_time, reminder_tool
from tools.screen_gui import OCRBox, find_ocr_matches
from tools.file_manager import smart_file_navigator
from tools.vision_ocr import extract_document_text, vision_and_ocr_tool
from tools.browser_chromium import _locate_element


class TestAgentTeamAndReplies(unittest.TestCase):
    def test_auto_router_domains_and_workflows(self) -> None:
        # Every command — simple, conversational, natural, or multi-step — goes straight to
        # the Parent Orchestrator with ZERO hardcoded regex domain traps!
        for sample in (
            "hello geno",
            "ازيك يا جينو",
            "علي الصوت",
            "open YouTube",
            "افتح يوتيوب",
            "ابحثلي عن ملف geno في الكمبيوتر",
            "صورني من الكاميرا",
            "احفظ عندك عندي مناقشة يوم السبت الساعة واحدة",
            "شوفلي إيه اللي قدامي",
            "شغّل أول واحد",
            "check if it worked",
            "play it",
            "اقرالي ده",
            "open YouTube search Osama Zero and play the latest video",
            "تشغل لآخر فيديو من بلاي لست نزل لأسامة Zero على يوتيوب",
            "Use the screenwriter to check",
        ):
            self.assertEqual(classify_route(sample), "parent", sample)

    def test_resolve_team_models_defaults_to_model_name(self) -> None:
        prev_p = os.environ.pop("GENO_PARENT_MODEL", None)
        prev_s = os.environ.pop("GENO_SUBAGENT_MODEL", None)
        try:
            cfg = LLMConfig(
                model="openai/gpt-oss-120b",
                api_key="test-key",
                base_url="https://api.groq.com/openai/v1",
            )
            sentinel = object()
            pm, sm, pn, sn = resolve_team_models(cfg, sentinel, lambda c: ("built", c.model))
            self.assertEqual(pn, "openai/gpt-oss-120b")
            self.assertEqual(sn, "openai/gpt-oss-120b")
            self.assertIs(pm, sentinel)
            self.assertIs(sm, sentinel)

            os.environ["GENO_SUBAGENT_MODEL"] = "openai/gpt-oss-20b"
            _, sm2, pn2, sn2 = resolve_team_models(cfg, sentinel, lambda c: ("built", c.model))
            self.assertEqual(pn2, "openai/gpt-oss-120b")
            self.assertEqual(sn2, "openai/gpt-oss-20b")
            self.assertEqual(sm2, ("built", "openai/gpt-oss-20b"))

            # Local Ollama MUST ignore cloud env/DB subagent models and stay 100% local (no 404s!)
            local_cfg = LLMConfig(
                model="qwen2.5:7b",
                api_key="ollama",
                base_url="http://localhost:11434/v1",
            )
            lpm, lsm, lpn, lsn = resolve_team_models(local_cfg, sentinel, lambda c: ("built", c.model))
            self.assertEqual(lpn, "qwen2.5:7b")
            self.assertEqual(lsn, "qwen2.5:7b")
            self.assertIs(lpm, sentinel)
            self.assertIs(lsm, sentinel)
        finally:
            if prev_p is not None:
                os.environ["GENO_PARENT_MODEL"] = prev_p
            else:
                os.environ.pop("GENO_PARENT_MODEL", None)
            if prev_s is not None:
                os.environ["GENO_SUBAGENT_MODEL"] = prev_s
            else:
                os.environ.pop("GENO_SUBAGENT_MODEL", None)

    def test_clean_spoken_reply_deduplication_and_language(self) -> None:
        ar_dup = "نعم أرى الشاشة أمامي لكن لا أستطيع التفاعل معها مباشرةنعم أرى الشاشة أمامي لكن لا أستطيع التفاعل معها مباشرة"
        self.assertEqual(
            _clean_spoken_reply(ar_dup),
            "نعم أرى الشاشة أمامي لكن لا أستطيع التفاعل معها مباشرة",
        )
        en_dup = (
            "I opened YouTube and searched for Osama Zero and played the most recent video for you to watch"
            "I opened YouTube and played the latest Osama Zero video for you to watch"
        )
        self.assertEqual(
            _clean_spoken_reply(en_dup),
            "I opened YouTube and searched for Osama Zero and played the most recent video for you to watch",
        )
        self.assertEqual(
            _clean_spoken_reply("تم فتح الملف\n[Executed: file_search [success]: ok]"),
            "تم فتح الملف",
        )
        self.assertEqual(_infer_reply_language("تشغل لآخر فيديو لأسامة Zero على يوتيوب", None), "ar")
        self.assertEqual(_infer_reply_language("open chrome please", None), "en")
        # Strip accidental Korean/Chinese leaks from local multilingual models (e.g. qwen2.5)
        self.assertEqual(_clean_spoken_reply("بدأت في 재생 화면에 표시된 동영상"), "بدأت في")
        from audio.audio_convert import DEFAULT_STT_PROMPT_AR, DEFAULT_STT_PROMPT_EN, _build_whisper_prompt
        import re as _re
        en_p = _build_whisper_prompt(DEFAULT_STT_PROMPT_EN, language="en")
        ar_p = _build_whisper_prompt(DEFAULT_STT_PROMPT_AR, language="ar")
        self.assertFalse(bool(_re.search(r"[\u0600-\u06FF]", en_p)), en_p)
        self.assertFalse(bool(_re.search(r"[A-Za-z]", ar_p)), ar_p)

    def test_tool_registry_and_specialist_coverage(self) -> None:
        tool_names = {t.name for t in get_langchain_tools()}
        for required in (
            "browser",
            "desktop_app",
            "file_manager",
            "system_power",
            "audio_media",
            "system_settings",
            "screen_gui",
            "vision_ocr",
            "web_search",
            "reminders",
            "run_shell",
        ):
            self.assertIn(required, tool_names)
        for domain, wanted in SPECIALIST_TOOL_NAMES.items():
            for w in wanted:
                self.assertIn(w, tool_names, f"Specialist '{domain}' references missing tool '{w}'")

    def test_dynamic_scoped_subagent_tool_docs_and_aliases(self) -> None:
        from agent.tools import get_parent_tool_catalog, get_tool_docs_for, resolve_tool_alias
        from agent.team_graph import GenoAgentTeam, _TEAM_DELEGATION_SEEN

        cat = get_parent_tool_catalog()
        self.assertIn("browser:", cat)
        self.assertIn("desktop_app:", cat)
        self.assertIn("system_power:", cat)
        self.assertIn("audio_media:", cat)
        self.assertIn("system_settings:", cat)
        self.assertIn("vision_ocr:", cat)
        self.assertIn("file_manager:", cat)

        self.assertEqual(resolve_tool_alias("chrome_browser"), "browser")
        self.assertEqual(resolve_tool_alias("firefox_browser"), "browser")
        self.assertEqual(resolve_tool_alias("volume_power"), "audio_media")
        self.assertEqual(resolve_tool_alias("display_control"), "system_settings")
        self.assertEqual(resolve_tool_alias("run_shell_script"), "run_shell")
        self.assertEqual(resolve_tool_alias("screen_controller"), "screen_gui")
        self.assertEqual(resolve_tool_alias("file_search"), "file_manager")
        self.assertEqual(resolve_tool_alias("smart_file_navigator"), "file_manager")
        docs = get_tool_docs_for(["desktop_app", "run_shell_script"])
        self.assertIn("gnome-control-center", docs)
        self.assertIn("run_shell", docs)
        self.assertNotIn("Unified Linux Web Browser", docs)

        team = object.__new__(GenoAgentTeam)
        team._tool_map = {t.name: t for t in get_langchain_tools()}
        self.assertEqual(
            team._resolve_requested_tools(["linux_app_controller", "screen_controller"]),
            ("desktop_app", "screen_gui"),
        )
        tok = _TEAM_DELEGATION_SEEN.set(set())
        try:
            err = team._run_scoped_subagent("run_shell_script", ["run_shell"])
            self.assertIn("Invalid delegation task", err)
            _TEAM_DELEGATION_SEEN.get().add(("desktop_app", "open settings language"))
            dup = team._run_scoped_subagent("open settings language", ["desktop_app"])
            self.assertIn("Blocked duplicate delegation", dup)
        finally:
            _TEAM_DELEGATION_SEEN.reset(tok)


class TestSTTAndOCRAndBrowser(unittest.TestCase):
    def test_stt_post_processing_preserves_numbers_and_protected_words(self) -> None:
        self.assertIn("3.5", post_process_text("version 3.5 at 10:30"))
        self.assertIn("10:30", post_process_text("version 3.5 at 10:30"))
        # Protected English words must not be corrupted into Linux/Chrome/Settings
        self.assertEqual(post_process_text("open the links").lower(), "open the links")
        self.assertEqual(post_process_text("ice cream").lower(), "ice cream")

    def test_ocr_strict_matching(self) -> None:
        boxes = [
            OCRBox(text="POST", left=10, top=10, width=40, height=20, conf=95.0),
            OCRBox(text="elemen", left=60, top=10, width=50, height=20, conf=90.0),
            OCRBox(text="Search", left=200, top=40, width=70, height=24, conf=96.0),
        ]
        # Short query "OS" must NOT match inside "POST"
        self.assertEqual(find_ocr_matches("OS", boxes, boxes), [])
        # "Delete" must NOT fuzzy-match unrelated "elemen"
        self.assertEqual(find_ocr_matches("Delete", boxes, boxes), [])
        # Exact target matches cleanly
        hits = find_ocr_matches("Search", boxes, boxes)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].text, "Search")

    def test_youtube_search_click_fallback(self) -> None:
        class _FakeLoc:
            def __init__(self, sel: str, cnt: int = 0) -> None:
                self.sel = sel
                self._cnt = cnt

            @property
            def first(self):
                return self

            def locator(self, sub: str):
                return _FakeLoc(f"{self.sel}>>{sub}", self._cnt if "search_query" in self.sel else 0)

            def count(self) -> int:
                return self._cnt

        class _FakePage:
            def locator(self, sel: str):
                return _FakeLoc(sel, 1 if "search_query" in sel else 0)

            def get_by_placeholder(self, *a, **k):
                return _FakeLoc("ph", 0)

            def get_by_role(self, *a, **k):
                return _FakeLoc("role", 0)

            def get_by_label(self, *a, **k):
                return _FakeLoc("lbl", 0)

            def get_by_text(self, *a, **k):
                return _FakeLoc("txt", 0)

        loc = _locate_element(_FakePage(), "input#search", for_input=False)
        self.assertIn("search_query", loc.sel)


class TestNewTools(unittest.TestCase):
    def test_smart_file_navigator_fuzzy_and_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "GENO_Project_Plan.pdf").write_text("pdf", encoding="utf-8")
            (root / "مناقشة_المشروع.docx").write_text("doc", encoding="utf-8")
            sub = root / "notes"
            sub.mkdir()
            (sub / "gino_draft.txt").write_text("draft", encoding="utf-8")

            # Fuzzy match with similar_names + file_types filter
            res = smart_file_navigator(
                query="geno",
                similar_names=["gino", "جينو"],
                search_path=str(root),
            )
            self.assertIn("GENO_Project_Plan.pdf", res)
            self.assertIn("gino_draft.txt", res)

            # Arabic normalized match ("مناقشه" matches "مناقشة")
            ar_res = smart_file_navigator(query="مناقشه", search_path=str(root))
            self.assertIn("مناقشة_المشروع.docx", ar_res)

            # Not-found guidance
            miss = smart_file_navigator(query="nonexistent_xyz_999", search_path=str(root))
            self.assertIn("No matching files", miss)

    def test_vision_ocr_docx_and_odt_document_reading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # Build minimal valid .docx archive
            docx_path = Path(tmp) / "meeting.docx"
            doc_xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                "<w:body><w:p><w:r><w:t>GENO Graduation Discussion Saturday 1 PM</w:t></w:r></w:p></w:body>"
                "</w:document>"
            )
            with zipfile.ZipFile(docx_path, "w") as zf:
                zf.writestr("word/document.xml", doc_xml)

            txt, kind = extract_document_text(docx_path)
            self.assertIn("Word", kind)
            self.assertIn("GENO Graduation Discussion Saturday 1 PM", txt)

            out = vision_and_ocr_tool(action="document", file_path=str(docx_path))
            self.assertIn("meeting.docx", out)
            self.assertIn("GENO Graduation Discussion", out)

    def test_personal_organizer_natural_due_time_and_crud(self) -> None:
        iso_ar = _resolve_due_time("يوم السبت الساعة 1 مساءً", None, None)
        self.assertIsNotNone(iso_ar)
        self.assertTrue(iso_ar.endswith("Z"))

        iso_en = _resolve_due_time("tomorrow 09:30", None, None)
        self.assertIsNotNone(iso_en)
        self.assertTrue(iso_en.endswith("Z"))

        # Test CRUD against an isolated temp SQLite database
        from database.db_manager import DatabaseManager

        prev_path = DatabaseManager.get_db_path()
        was_conn = DatabaseManager.is_connected()
        with tempfile.TemporaryDirectory() as tmp:
            test_db = Path(tmp) / "test_geno.db"
            try:
                if DatabaseManager.is_connected():
                    DatabaseManager.close()
                DatabaseManager.configure(test_db)
                DatabaseManager.connect()
                add_res = reminder_tool(
                    action="add",
                    title="مناقشة المشروع",
                    due_time="يوم السبت الساعة 1 مساءً",
                )
                self.assertIn("Reminder created", add_res)
                pending_res = reminder_tool(action="pending")
                self.assertIn("مناقشة المشروع", pending_res)
            finally:
                if DatabaseManager.is_connected():
                    DatabaseManager.close()
                DatabaseManager.configure(prev_path)
                if was_conn:
                    DatabaseManager.connect()

    def test_reminder_watcher_defers_while_busy_and_catches_missed(self) -> None:
        import threading
        import time
        from database.db_manager import DatabaseManager
        from database.tasks import TaskManager
        import tools.reminders as rt

        prev_path = DatabaseManager.get_db_path()
        was_conn = DatabaseManager.is_connected()
        busy_flag = {"busy": True}
        delivered: list[list[dict]] = []
        got_evt = threading.Event()

        def _on_due(batch):
            delivered.append(batch)
            got_evt.set()

        with tempfile.TemporaryDirectory() as tmp:
            test_db = Path(tmp) / "test_rem_defer.db"
            try:
                rt.stop_reminder_watcher()
                rt._notified_ids.clear()
                if DatabaseManager.is_connected():
                    DatabaseManager.close()
                DatabaseManager.configure(test_db)
                DatabaseManager.connect()

                # Create an overdue/missed reminder (due 10 minutes ago)
                TaskManager.create_reminder(
                    title="تنبيه قديم فات موعده",
                    due_time="2020-01-01T10:00:00.000Z",
                )

                rt.start_reminder_watcher(
                    on_due=_on_due,
                    is_busy=lambda: busy_flag["busy"],
                    post_busy_delay=0.35,
                    startup_delay=0.05,
                    idle_check_seconds=2.0,
                )
                # While busy, the reminder MUST NOT fire!
                time.sleep(0.45)
                self.assertEqual(len(delivered), 0, "Reminder fired while agent was busy!")

                # Release busy -> should wait post_busy_delay (0.35s) and then fire
                t_release = time.monotonic()
                busy_flag["busy"] = False
                self.assertTrue(got_evt.wait(timeout=3.0), "Reminder never fired after idle!")
                elapsed = time.monotonic() - t_release
                self.assertGreaterEqual(elapsed, 0.25, "Reminder did not wait post_busy_delay!")
                self.assertEqual(len(delivered), 1)
                self.assertEqual(delivered[0][0]["title"], "تنبيه قديم فات موعده")
                self.assertTrue(delivered[0][0]["_missed"])
            finally:
                rt.stop_reminder_watcher()
                rt._notified_ids.clear()
                if DatabaseManager.is_connected():
                    DatabaseManager.close()
                DatabaseManager.configure(prev_path)
                if was_conn:
                    DatabaseManager.connect()

    def test_screen_ocr_ui_role_classification_and_repeat_click_warning(self):
        import cv2
        import numpy as np
        from unittest.mock import patch
        from tools import screen_gui as sc

        # Build a synthetic dark GNOME-like Settings screen:
        # 1) Plain static label "Language" on the left + bordered pill button "English" on the right
        # 2) Wide bordered input box "Search settings" below
        # 3) Solid borderless blue accent button "Apply"
        img = np.full((360, 720, 3), (38, 38, 38), dtype=np.uint8)

        # Bordered button around "English" (x=340..490, y=64..106)
        cv2.rectangle(img, (340, 64), (490, 106), (62, 62, 62), thickness=-1)
        cv2.rectangle(img, (340, 64), (490, 106), (130, 130, 130), thickness=1)

        # Wide bordered input box around "Search settings" (x=60..560, y=150..192)
        cv2.rectangle(img, (60, 150), (560, 192), (52, 52, 52), thickness=-1)
        cv2.rectangle(img, (60, 150), (560, 192), (140, 140, 140), thickness=1)

        # Borderless filled blue accent button around "Apply" (x=520..640, y=240..280)
        cv2.rectangle(img, (520, 240), (640, 280), (210, 110, 40), thickness=-1)

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "synthetic_settings.png"
            cv2.imwrite(str(img_path), img)

            b_label = sc.OCRBox(text="Language", left=72, top=76, width=82, height=18)
            b_btn = sc.OCRBox(text="English", left=372, top=76, width=68, height=18)
            b_input = sc.OCRBox(text="Search settings", left=78, top=162, width=130, height=18)
            b_accent = sc.OCRBox(text="Apply", left=552, top=251, width=54, height=18)

            sc._annotate_ui_roles_with_opencv(img_path, [b_label, b_btn, b_input, b_accent])

            self.assertEqual(b_label.role, "LABEL", "Static 'Language' text next to a button must be LABEL")
            self.assertEqual(b_btn.role, "BUTTON", "Bordered 'English' button must be BUTTON")
            self.assertEqual(b_input.role, "INPUT", "Wide 'Search settings' box must be INPUT")
            self.assertEqual(b_accent.role, "BUTTON", "Solid-fill accent 'Apply' pill must be BUTTON")

        # Verify repeat-click-same-spot warning
        sc._LAST_CLICK_POS.update({"x": None, "y": None, "ts": 0.0})
        with patch.object(sc, "_input_click", return_value="mock-backend"):
            ok1, msg1 = sc._run_single_screen_action(action="click", x=120, y=85)
            ok2, msg2 = sc._run_single_screen_action(action="click", x=124, y=88)
        self.assertTrue(ok1 and ok2)
        self.assertNotIn("WARNING:", msg1)
        self.assertIn("WARNING:", msg2)
        self.assertIn("[LABEL]/[TEXT]", msg2)

    def test_routing_json_leak_cleanup_tpd_cooldown_and_clickable_ocr_priority(self):
        from agent.langchain_agent import (
            _MODEL_COOLDOWN_UNTIL,
            _clean_spoken_reply,
            is_model_on_cooldown,
            mark_model_rate_limited,
        )
        from agent.team_graph import classify_route
        from tools import screen_gui as sc

        # 1) Arabic settings & language-change routing
        self.assertEqual(
            classify_route("أنت الآن أمام الإعدادات، اللغة، غير اللغة من الإنجليزية إلى العربية."),
            "parent",
        )
        self.assertEqual(
            classify_route("هتلاقي إعدادات اللغة تحت خيارات النظام"),
            "parent",
        )
        # Every command now routes directly to Parent Orchestrator (zero hardcoded regex domain traps)
        self.assertEqual(classify_route("Try now search and miss the files"), "parent")
        self.assertEqual(classify_route("Search latest Egyptian news and save in 5 files"), "parent")
        self.assertEqual(classify_route("ابحثلي عن ملف geno"), "parent")

        # 2) Leaked JSON tool-call sanitization
        leaked = (
            '{"browser_web_app": {"action": "sequence", "app_name": "gnome-control-center", '
            '"steps": [{"action": "click", "element_name": "Language"}]}} '
            "تم تغيير لغة النظام بنجاح"
        )
        cleaned = _clean_spoken_reply(leaked)
        self.assertEqual(cleaned, "تم تغيير لغة النظام بنجاح")
        self.assertNotIn("browser", cleaned.lower())
        self.assertNotIn("sequence", cleaned.lower())

        # 3) TPD / long-429 per-model cooldown (short TPM blips like 7s must NOT lock out the model!)
        _MODEL_COOLDOWN_UNTIL.clear()
        short_exc = RuntimeError("Error 429: Please try again in 380ms")
        self.assertEqual(mark_model_rate_limited("test/short-model", short_exc), 0.0)
        self.assertEqual(is_model_on_cooldown("test/short-model"), 0.0)

        tpm_blip_exc = RuntimeError("Error 429: Rate limit reached on TPM. Please try again in 7.5s")
        self.assertEqual(mark_model_rate_limited("test/tpm-model", tpm_blip_exc), 0.0)
        self.assertEqual(is_model_on_cooldown("test/tpm-model"), 0.0)

        tpd_exc = RuntimeError(
            "Error code: 429 - Rate limit reached for model `openai/gpt-oss-20b` on tokens per day (TPD): "
            "Limit 200000, Used 198897. Please try again in 17m47.04s."
        )
        cd = mark_model_rate_limited("openai/gpt-oss-20b", tpd_exc)
        self.assertGreaterEqual(cd, 300.0)
        self.assertGreater(is_model_on_cooldown("openai/gpt-oss-20b"), 0.0)
        _MODEL_COOLDOWN_UNTIL.clear()

        # 4) find_ocr_matches prefers clickable [ROW]/[BUTTON] over titlebar [TEXT]
        titlebar = sc.OCRBox(text="Region & Language", left=1010, top=44, width=180, height=22, role="TEXT")
        clickable_row = sc.OCRBox(text="Region & Language", left=620, top=320, width=180, height=22, role="ROW")
        matches = sc.find_ocr_matches("Region & Language", [titlebar, clickable_row], [])
        self.assertEqual(matches[0].top, 320)
        self.assertEqual(matches[0].role, "ROW")

        # 5) Patient TPM retry middleware honors Groq's 14.06s Retry-After and retries cleanly
        from unittest.mock import patch
        from agent import langchain_agent as la

        mw = la._build_tpm_retry_middleware(max_retries=3, max_wait_s=28.0)
        calls = {"n": 0}
        slept = []

        def _flaky_handler(_req):
            calls["n"] += 1
            if calls["n"] < 3:
                raise RuntimeError(
                    "Error code: 429 - Rate limit reached on tokens per minute (TPM): "
                    "Please try again in 14.0625s."
                )
            return "SUCCESS_AFTER_WAIT"

        with patch.object(la.time, "sleep", side_effect=lambda s: slept.append(s)):
            out = mw.wrap_model_call(object(), _flaky_handler)
        self.assertEqual(out, "SUCCESS_AFTER_WAIT")
        self.assertEqual(calls["n"], 3)
        self.assertEqual(len(slept), 2)
        self.assertGreaterEqual(slept[0], 14.0)

    def test_file_manager_crud_membership_defaults_autostart_and_offline_deb(self):
        import os
        from unittest.mock import patch
        from tools.file_manager import file_manager
        from database.user_preference import SYSTEM_PREFERENCE_SPECS
        import paths as paths_mod

        # 1) Full File Manager CRUD without terminal
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "geno_proj"
            r_dir = file_manager(action="create_folder", path=str(base))
            self.assertIn("Created folder", r_dir)
            self.assertTrue(base.is_dir())

            f1 = base / "notes.txt"
            r_wr = file_manager(action="create_file", path=str(f1), content="Hello GENO")
            self.assertIn("Saved file", r_wr)
            file_manager(action="append_file", path=str(f1), content="\nLine 2")
            r_rd = file_manager(action="read_file", path=str(f1))
            self.assertIn("Hello GENO", r_rd)
            self.assertIn("Line 2", r_rd)

            r_ls = file_manager(action="list", path=str(base))
            self.assertIn("notes.txt", r_ls)

            f2 = base / "notes_copy.txt"
            self.assertIn("Copied", file_manager(action="copy", path=str(f1), destination=str(f2)))
            self.assertTrue(f2.is_file())

            f3 = base / "renamed.txt"
            self.assertIn("Moved", file_manager(action="move", path=str(f2), destination=str(f3)))
            self.assertTrue(f3.is_file())
            self.assertFalse(f2.exists())

            r_info = file_manager(action="info", path=str(f3))
            self.assertIn("File:", r_info)

            with patch.dict(os.environ, {"XDG_DATA_HOME": str(base / "_xdg_data")}):
                r_del = file_manager(action="delete", path=str(f3))
                self.assertIn("Moved file to Trash", r_del)
                self.assertFalse(f3.exists())
                self.assertTrue((base / "_xdg_data" / "Trash" / "files" / "renamed.txt").is_file())
                self.assertTrue((base / "_xdg_data" / "Trash" / "info" / "renamed.txt.trashinfo").is_file())

            # Safety guard: refuse deleting $HOME or /
            self.assertIn("Refusing to delete protected", file_manager(action="delete", path=str(Path.home())))

        # 2) Default LLM & Voice modes are Membership (`subscription`) out of the box
        self.assertEqual(SYSTEM_PREFERENCE_SPECS["ai_mode"].default, "subscription")
        self.assertEqual(SYSTEM_PREFERENCE_SPECS["stt_mode"].default, "subscription")
        self.assertEqual(SYSTEM_PREFERENCE_SPECS["stt_mode"].choices, ("subscription", "cloud", "local"))

        # 3) Launch at startup writes XDG autostart pointing to daemon+tray ONLY (NEVER auto-opens GUI!)
        with tempfile.TemporaryDirectory() as tmp_cfg:
            seen_cmds = []

            def _fake_run(cmd, *args, **kwargs):
                seen_cmds.append(list(cmd))
                return type("R", (), {"returncode": 0, "stdout": "yes"})()

            with patch.dict(os.environ, {"XDG_CONFIG_HOME": tmp_cfg}), patch.object(
                paths_mod.subprocess, "run", side_effect=_fake_run
            ):
                res_on = paths_mod.apply_launch_at_startup(True)
                self.assertTrue(res_on["autostart_ok"])
                self.assertTrue(paths_mod.is_launch_at_startup_enabled())
                desk = Path(tmp_cfg) / "autostart" / f"{paths_mod.APP_ID}.desktop"
                self.assertTrue(desk.is_file())
                txt = desk.read_text(encoding="utf-8")
                self.assertIn("X-GNOME-Autostart-enabled=true", txt)
                self.assertIn("Hidden=false", txt)
                self.assertTrue(
                    "--daemon" in txt or "geno-daemon" in txt,
                    f"Autostart must launch daemon+tray only, not GUI: {txt}",
                )
                wants = Path(tmp_cfg) / "systemd" / "user" / "default.target.wants" / "geno-daemon.service"
                self.assertTrue(wants.is_symlink() or wants.exists())

                seen_cmds.clear()
                paths_mod.apply_launch_at_startup(False)
                self.assertFalse(desk.exists())
                self.assertFalse(wants.is_symlink() or wants.exists())
                self.assertFalse(paths_mod.is_launch_at_startup_enabled())
                # Turning OFF "Launch at startup" must NEVER pass `--now` (would kill live daemon & close GUI!)
                self.assertFalse(
                    any("--now" in cmd for cmd in seen_cmds),
                    f"apply_launch_at_startup(False) must NOT use --now: {seen_cmds}",
                )

        # 4) Offline .deb build uses Suggests (never Recommends) so offline apt install doesn't stall
        deb_script = (paths_mod.PROJECT_ROOT / "packaging" / "deb" / "build_deb.sh").read_text(encoding="utf-8")
        self.assertIn("Suggests:", deb_script)
        self.assertNotIn("\nRecommends:", deb_script)

    def test_prelogin_device_fingerprint_voice_parser_and_keyboard_helper_socket(self):
        import os
        import stat
        import threading
        import time
        from unittest.mock import patch
        import device_identity as di
        from database.db_manager import DatabaseManager
        from tools import voice_login as sl

        # 1) Stable device fingerprint independent of current working directory ($PWD)
        fp1 = di.get_device_fingerprint(force_refresh=True)
        self.assertEqual(len(fp1), 64)
        prev_cwd = os.getcwd()
        try:
            os.chdir("/tmp")
            fp2 = di.get_device_fingerprint(force_refresh=True)
        finally:
            os.chdir(prev_cwd)
        self.assertEqual(fp1, fp2, "Device fingerprint must NOT depend on $PWD")

        # 2) Pre-login token stored in SQLite with chmod 0600 and cleared on logout
        prev_db = DatabaseManager.get_db_path()
        was_conn = DatabaseManager.is_connected()
        with tempfile.TemporaryDirectory() as tmp:
            tdb = Path(tmp) / "prelogin_test.db"
            try:
                if DatabaseManager.is_connected():
                    DatabaseManager.close()
                DatabaseManager.configure(tdb)
                DatabaseManager.connect()
                # Non-expired fake JWT (`{"exp": 4102444800, "scope": "prelogin_stt"}`)
                fake_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJleHAiOjQxMDI0NDQ4MDAsInNjb3BlIjoicHJlbG9naW5fc3R0In0.sig"
                self.assertTrue(di.save_prelogin_token(fake_jwt))
                self.assertEqual(di.get_prelogin_token(), fake_jwt)
                mode = stat.S_IMODE(tdb.stat().st_mode)
                self.assertEqual(mode, 0o600)
                di.clear_prelogin_token()
                self.assertEqual(di.get_prelogin_token(), "")
            finally:
                if DatabaseManager.is_connected():
                    DatabaseManager.close()
                DatabaseManager.configure(prev_db)
                if was_conn:
                    DatabaseManager.connect()

        # 3) Bilingual Arabic & English voice login password parser
        self.assertEqual(sl.parse_voice_login_password("سجل دخول بكلمة سر 1234"), "1234")
        self.assertEqual(sl.parse_voice_login_password("سجلي دخول بكلمة سر واحد اتنين تلاتة أربعة"), "1234")
        self.assertEqual(sl.parse_voice_login_password("افتح الجهاز بالباسورد ١٢٣٤"), "1234")
        self.assertEqual(sl.parse_voice_login_password("log in with password secret99"), "secret99")
        self.assertEqual(sl.parse_voice_login_password("unlock screen with password one two three"), "123")
        self.assertIsNone(sl.parse_voice_login_password("افتح يوتيوب وشغل قرآن"))

        # 3b) Native /dev/uinput keymap covers digits, letters, uppercase, and password symbols
        for sample_ch in "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!@#$%^&*()-_=+ ":
            self.assertIn(sample_ch, sl._ASCII_KEYMAP, f"Missing uinput keycode for {sample_ch!r}")
        self.assertEqual(sl._ASCII_KEYMAP["1"], (2, False))
        self.assertEqual(sl._ASCII_KEYMAP["A"], (30, True))
        self.assertEqual(sl._ASCII_KEYMAP["@"], (3, True))

        # 4) Unix-socket keyboard helper enforces locked-screen check & types via uinput/ydotool
        typed = []
        enters = []
        with tempfile.TemporaryDirectory() as tmp:
            sock_path = str(Path(tmp) / "login_helper.sock")
            locked_state = {"locked": False, "mode": "unlocked"}

            ready_evt = threading.Event()
            stop_evt = threading.Event()
            clears = []
            with patch.object(sl, "is_login_or_lock_screen", side_effect=lambda: (locked_state["locked"], locked_state["mode"])), \
                 patch.object(sl, "ydotool_type", side_effect=lambda txt, delay_ms=35: typed.append(txt)), \
                 patch.object(sl, "ydotool_press_enter", side_effect=lambda: enters.append(1)), \
                 patch.object(sl, "ydotool_clear_input", side_effect=lambda: clears.append(1)), \
                 patch.object(sl.time, "sleep", return_value=None):
                t = threading.Thread(
                    target=sl.serve_login_helper,
                    kwargs={
                        "socket_path": sock_path,
                        "allowed_uid": os.getuid(),
                        "ready_event": ready_evt,
                        "stop_event": stop_evt,
                    },
                    daemon=True,
                )
                t.start()
                try:
                    self.assertTrue(ready_evt.wait(timeout=2.0))

                    # Must REFUSE when session is unlocked!
                    ok_u, err_u = sl.send_system_login_password("1234", socket_path=sock_path)
                    self.assertFalse(ok_u)
                    self.assertIn("session_not_locked", err_u)
                    self.assertEqual(typed, [])

                    # Must SUCCEED when on lock screen (no pre-Enter)!
                    locked_state["locked"] = True
                    locked_state["mode"] = "locked"
                    ok_l, msg_l = sl.send_system_login_password("1234", socket_path=sock_path)
                    self.assertTrue(ok_l, msg_l)
                    self.assertEqual(typed, ["1234"])
                    self.assertEqual(len(enters), 1)
                    self.assertEqual(len(clears), 0)

                    # GDM Attempt 1: opens password box (pre-Enter) + submits (2 Enters total)
                    typed.clear()
                    enters.clear()
                    clears.clear()
                    locked_state["mode"] = "gdm"
                    ok_g1, msg_g1 = sl.send_system_login_password("wrong1", socket_path=sock_path)
                    self.assertTrue(ok_g1, msg_g1)
                    self.assertEqual(typed, ["wrong1"])
                    self.assertEqual(len(enters), 2)
                    self.assertEqual(len(clears), 0)

                    # GDM Attempt 2 (retry after wrong password): NO extra pre-Enter (1 Enter only + Ctrl+A/Backspace clear!)
                    typed.clear()
                    enters.clear()
                    clears.clear()
                    ok_g2, msg_g2 = sl.send_system_login_password("right2", socket_path=sock_path)
                    self.assertTrue(ok_g2, msg_g2)
                    self.assertEqual(typed, ["right2"])
                    self.assertEqual(len(enters), 1)
                    self.assertEqual(len(clears), 1)
                finally:
                    stop_evt.set()
                    t.join(timeout=2.0)

        # 5) Locked-screen LLM priority: Local Ollama FIRST -> Pre-Login Membership LLM SECOND -> Regex fallback THIRD
        import backend_client as bc

        # Tier 1: Local Ollama handles complex spoken password with uppercase + symbol, skipping GAS!
        with patch.object(
            sl,
            "_extract_password_via_local_ollama",
            return_value={"is_login": True, "password": "Cobra@2026", "reply": "جاري الدخول", "source": "local_ollama"},
        ), patch.object(bc, "prelogin_llm_extract_password", side_effect=AssertionError("Should NOT call GAS when Ollama succeeds")):
            r1 = sl.resolve_prelogin_voice_login("سجل دخول بكلمة سر كابيتال C o b r a آت 2026", language="ar")
            self.assertEqual(r1["source"], "local_ollama")
            self.assertEqual(r1["password"], "Cobra@2026")

        # Tier 2: Ollama absent -> falls back to Pre-Login Membership LLM via GAS
        with patch.object(sl, "_extract_password_via_local_ollama", return_value=None), \
             patch.object(bc, "prelogin_llm_extract_password", return_value=(True, {"is_login": True, "password": "Ahmed#99", "reply": "جاري الدخول"}, "")):
            r2 = sl.resolve_prelogin_voice_login("سجل دخول بكلمة سر أحمد شباك 99", language="ar")
            self.assertEqual(r2["source"], "prelogin_membership")
            self.assertEqual(r2["password"], "Ahmed#99")

        # Tier 3: Both Ollama & GAS unavailable -> local regex fallback still rescues numeric/simple passwords
        with patch.object(sl, "_extract_password_via_local_ollama", return_value=None), \
             patch.object(bc, "prelogin_llm_extract_password", return_value=(False, {}, "offline")):
            r3 = sl.resolve_prelogin_voice_login("سجل دخول بكلمة سر 1234", language="ar")
            self.assertEqual(r3["source"], "local_regex")
            self.assertEqual(r3["password"], "1234")

        # Tier 3 rescue even when GAS returns HTTP 200 safe default `{is_login: False, password: ""}`
        with patch.object(sl, "_extract_password_via_local_ollama", return_value=None), \
             patch.object(bc, "prelogin_llm_extract_password", return_value=(True, {"is_login": False, "password": "", "reply": ""}, "")):
            r4 = sl.resolve_prelogin_voice_login("سجل بكلمة سر 123", language="ar")
            self.assertEqual(r4["source"], "local_regex")
            self.assertEqual(r4["password"], "123")
            r5 = sl.resolve_prelogin_voice_login("my password 123", language="en")
            self.assertEqual(r5["source"], "local_regex")
            self.assertEqual(r5["password"], "123")

    def test_portaudio_loader_system_deps_and_daemon_exit_signal(self) -> None:
        import ctypes.util
        import threading
        from unittest.mock import patch

        from audio import portaudio_loader
        import system_deps
        from ipc import GenoIPCClient, GenoIPCServer

        # 1) PortAudio fallback must locate libportaudio.so.2 even when ctypes.util.find_library returns None
        portaudio_loader.ensure_portaudio_findable()
        with patch.object(portaudio_loader, "_ORIG_FIND_LIBRARY", return_value=None):
            resolved = ctypes.util.find_library("portaudio")
            self.assertIsNotNone(resolved)
            self.assertIn("libportaudio", str(resolved))

        # 2) system_deps must include PortAudio and System Tray specs
        labels = {spec.label for spec in system_deps._SPECS}
        self.assertIn("PortAudio", labels)
        self.assertIn("System Tray", labels)
        st = system_deps.get_system_deps_status()
        self.assertIn("installed", st)
        self.assertIn("missing", st)

        # 3) GUI IPC subscriber must emit `daemon_exited` once a connected daemon stops
        with tempfile.TemporaryDirectory() as tmpdir:
            sock_path = Path(tmpdir) / "daemon.sock"

            def _handler(req: dict) -> dict:
                cmd = req.get("cmd")
                if cmd == "ping":
                    return {"ok": True, "pid": os.getpid()}
                if cmd == "status":
                    return {"ok": True, "pid": os.getpid(), "status": "waiting"}
                if cmd == "get_logs":
                    return {"ok": True, "logs": []}
                return {"ok": True}

            srv = GenoIPCServer(_handler, socket_path=sock_path)
            srv.start()
            events: list[dict] = []
            connected_evt = threading.Event()
            exited_evt = threading.Event()
            stop_evt = threading.Event()

            def _on_evt(evt: dict) -> None:
                events.append(evt)
                if evt.get("event") == "status":
                    connected_evt.set()
                elif evt.get("event") == "daemon_exited":
                    exited_evt.set()

            client = GenoIPCClient(socket_path=sock_path)
            t = client.subscribe_background(_on_evt, stop_evt, role="gui")
            try:
                self.assertTrue(connected_evt.wait(timeout=3.0), "GUI subscriber did not receive initial status")
                srv.stop()
                self.assertTrue(exited_evt.wait(timeout=3.0), f"Expected daemon_exited event, got: {events}")
            finally:
                stop_evt.set()
                srv.stop()
                t.join(timeout=2.0)

    def test_gas_chat_proxy_token_injection_and_429_daily_limit_handling(self) -> None:
        import json
        from unittest.mock import patch
        import httpx

        import backend_client as bc
        import secrets_store
        from agent.langchain_agent import _build_tpm_retry_middleware

        captured: dict = {}

        def _mock_handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["body"] = json.loads(request.read().decode("utf-8"))
            return httpx.Response(
                200,
                json={"status": 429, "error": "daily_limit_reached", "message": "Daily quota reached"},
            )

        exec_url = "https://script.google.com/macros/s/TEST_DEPLOYMENT/exec"
        with patch.object(secrets_store, "get_auth_token", return_value="jwt_user_secret_123"):
            cli = bc.build_apps_script_http_client(
                exec_url,
                transport=httpx.MockTransport(_mock_handler),
            )
            try:
                resp = cli.post(
                    f"{exec_url}/chat/completions",
                    json={"model": "openai/gpt-oss-120b", "messages": [{"role": "user", "content": "hi"}]},
                )
            finally:
                cli.close()

        self.assertEqual(captured["url"], exec_url)
        self.assertEqual(captured["body"]["action"], "chat")
        self.assertEqual(captured["body"]["token"], "jwt_user_secret_123")
        self.assertEqual(resp.status_code, 429)
        self.assertEqual(resp.json()["error"]["code"], "daily_limit_reached")

        # Outer TPM retry middleware must NOT sleep/retry on `daily_limit_reached`
        mw = _build_tpm_retry_middleware(max_retries=3, max_wait_s=5.0)
        calls = {"n": 0}

        def _fail_quota(_req):
            calls["n"] += 1
            raise RuntimeError("Error code: 429 - {'error': {'code': 'daily_limit_reached'}}")

        with self.assertRaises(RuntimeError):
            mw.wrap_model_call(object(), _fail_quota)
        self.assertEqual(calls["n"], 1)

    def test_delete_confirmation_guard_for_file_manager_and_shell(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch
        import json

        from agent import langchain_agent as la

        # 1) High-risk shell delete tokens must ALWAYS be detected
        self.assertTrue(la._is_high_risk_script("rm -rf /tmp/foo"))
        self.assertTrue(la._is_high_risk_script("rmdir /tmp/bar"))
        self.assertTrue(la._is_high_risk_script("unlink /tmp/baz"))
        self.assertTrue(la._is_high_risk_script("shred -u /tmp/secret"))
        self.assertFalse(la._is_high_risk_script("mkdir -p /tmp/newdir"))

        mw = la._build_shell_confirmation_middleware(confirm_destructive=True, approved_threads={"t1"})

        # 2) Non-delete file_manager action must execute without interrupt
        ran = {"n": 0}
        req_list = SimpleNamespace(
            tool_call={"name": "file_manager", "id": "c1", "args": {"action": "list", "path": "/tmp"}}
        )
        res_list = mw.wrap_tool_call(req_list, lambda _r: (ran.__setitem__("n", ran["n"] + 1) or "LIST_OK"))
        self.assertEqual(res_list, "LIST_OK")
        self.assertEqual(ran["n"], 1)

        # 3) file_manager(action='delete') on non-existent or protected path must reject BEFORE interrupt()
        missing_interrupts: list = []
        req_missing = SimpleNamespace(
            tool_call={"name": "file_manager", "id": "c2m", "args": {"action": "delete", "path": "/tmp/geno_nonexistent_test_file_xyz"}}
        )
        req_desktop = SimpleNamespace(
            tool_call={"name": "file_manager", "id": "c2p", "args": {"action": "delete", "path": str(Path.home() / "Desktop")}}
        )
        with patch.object(la, "interrupt", side_effect=lambda p: (missing_interrupts.append(p), True)[1]):
            res_missing = mw.wrap_tool_call(req_missing, lambda _r: "SHOULD_NOT_RUN")
            res_desktop = mw.wrap_tool_call(req_desktop, lambda _r: "SHOULD_NOT_RUN")
        self.assertEqual(missing_interrupts, [])
        self.assertIn("does not exist", str(res_missing.content))
        self.assertIn("protected directory", str(res_desktop.content).lower())

        # 4) file_manager(action='delete') on real existing path: rejected -> must NOT call handler; approved -> executes!
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            real_target = Path(tmpdir) / "test_dir"
            real_target.mkdir()
            deleted = {"n": 0}
            captured_payload: dict = {}
            req_del = SimpleNamespace(
                tool_call={"name": "file_manager", "id": "c2", "args": {"action": "delete", "path": str(real_target)}}
            )

            def _fake_interrupt_reject(payload):
                captured_payload.update(payload)
                return False

            with patch.object(la, "interrupt", side_effect=_fake_interrupt_reject):
                res_rej = mw.wrap_tool_call(req_del, lambda _r: (deleted.__setitem__("n", deleted["n"] + 1) or "DELETED"))

            self.assertEqual(deleted["n"], 0)
            self.assertEqual(captured_payload.get("tool"), "file_manager")
            self.assertEqual(captured_payload.get("action"), "delete")
            self.assertEqual(captured_payload.get("path"), str(real_target.resolve()))
            rej_body = json.loads(res_rej.content)
            self.assertEqual(rej_body["status"], "rejected")

            with patch.object(la, "interrupt", return_value=True):
                res_ok = mw.wrap_tool_call(req_del, lambda _r: (deleted.__setitem__("n", deleted["n"] + 1) or "DELETED"))
            self.assertEqual(deleted["n"], 1)
            self.assertEqual(res_ok, "DELETED")

        # 5) GenoController._handle_react_turn must format Arabic/English delete confirmation cleanly
        from agent.controller import GenoController, State
        from config import load_config

        spoken: list[str] = []
        ctrl = GenoController(
            load_config(),
            parser=None,
            registry=None,
            on_result=lambda _intent, *, message=None, **_kw: spoken.append(str(message or "")),
            language="ar",
        )
        fake_turn = la.AgentTurnResult(
            interrupted=True,
            interrupt_payload={"tool": "file_manager", "action": "delete", "path": "~/Egypt_latest_news.txt"},
            thread_id="t-del",
        )
        ctrl._handle_react_turn("احذف ملف", fake_turn)
        self.assertEqual(ctrl.state, State.CONFIRMING)
        self.assertTrue(spoken and "Egypt_latest_news.txt" in spoken[0])

    def test_mcp_client_registry_persistence_and_keyring_isolation(self) -> None:
        from unittest.mock import patch
        import mcp_registry as mr
        import secrets_store
        from database.db_manager import DatabaseManager

        self.assertTrue(mr.is_valid_mcp_url("https://mcp.gmail.example/mcp"))
        self.assertTrue(mr.is_valid_mcp_url("http://127.0.0.1:8000/mcp"))
        self.assertFalse(mr.is_valid_mcp_url("ftp://bad.example"))
        self.assertFalse(mr.is_valid_mcp_url("not-a-url"))
        self.assertEqual(len(mr.MCP_APP_CATALOG), 6)

        stored_secrets: dict[str, str] = {}
        prev_db = DatabaseManager._db_path
        was_conn = DatabaseManager.is_connected()
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test_mcp.db"
            try:
                if DatabaseManager.is_connected():
                    DatabaseManager.close()
                DatabaseManager.configure(db_path)
                DatabaseManager.connect()
                with patch.object(secrets_store, "set_mcp_client_secret", side_effect=lambda sid, sec: (stored_secrets.__setitem__(sid, sec) or True)), \
                     patch.object(secrets_store, "delete_mcp_client_secret", side_effect=lambda sid: stored_secrets.pop(sid, None)):
                    ok, rec, err = mr.upsert_mcp_server(
                        name="Notion",
                        url="https://mcp.notion.example/mcp",
                        server_id="notion",
                        auth_type="api_key",
                        api_key="secret_tok_999",
                        custom=False,
                    )
                    self.assertTrue(ok, err)
                    self.assertEqual(rec["id"], "notion")
                    self.assertEqual(stored_secrets.get("notion"), "secret_tok_999")

                    loaded = mr.load_mcp_servers()
                    self.assertEqual(len(loaded), 1)
                    self.assertEqual(loaded[0]["name"], "Notion")
                    self.assertNotIn("secret_tok_999", str(loaded))

                    ok_t, msg_t = mr.test_mcp_server_connection(loaded[0])
                    self.assertTrue(ok_t, msg_t)

                    self.assertTrue(mr.remove_mcp_server("notion"))
                    self.assertEqual(mr.load_mcp_servers(), [])
                    self.assertNotIn("notion", stored_secrets)
            finally:
                if DatabaseManager.is_connected():
                    DatabaseManager.close()
                DatabaseManager.configure(prev_db)
                if was_conn:
                    DatabaseManager.connect()

    def test_consolidated_linux_tools_and_default_browser(self) -> None:
        from unittest.mock import patch
        import agent.langchain_agent as la
        from agent.controller import GenoController, State
        from config import Config
        from tools.audio_media import _normalize_percent, audio_media
        from tools.browser import _parse_desktop_id, browser_controller, resolve_browser_target
        from tools.desktop_app import linux_app_controller
        from tools.system_power import system_power
        from tools.system_settings import system_settings

        # 1. Default browser `.desktop` parsing & routing
        self.assertEqual(_parse_desktop_id("firefox_firefox.desktop"), ("firefox", "firefox"))
        self.assertEqual(_parse_desktop_id("com.google.Chrome.desktop"), ("chromium", "chrome"))
        self.assertEqual(_parse_desktop_id("brave-browser.desktop"), ("chromium", "brave"))
        self.assertEqual(_parse_desktop_id("microsoft-edge.desktop"), ("chromium", "edge"))
        self.assertEqual(resolve_browser_target("فايرفوكس"), ("firefox", "firefox"))
        self.assertEqual(resolve_browser_target("brave"), ("chromium", "brave"))
        with patch("tools.browser.get_default_browser", return_value=("firefox", "firefox")):
            self.assertEqual(resolve_browser_target("default"), ("firefox", "firefox"))
        self.assertIn("Default browser:", browser_controller("default_browser"))

        # 2. Power actions require confirmation & never hang on `sudo`
        for act in ("shutdown", "reboot", "suspend", "logout"):
            self.assertIn("Needs confirmation", system_power(act))
            self.assertIn("Cancelled", system_power(act, confirm=lambda _: False))

        # Controller generates clear Arabic spoken prompt for system_power interrupt
        spoken: list[str] = []
        ctrl = GenoController(
            config=Config(),
            parser=None,
            agent=None,
            registry=None,
            on_result=lambda _intent, *, message=None, **_kw: spoken.append(str(message or "")),
            language="ar",
        )
        ctrl._handle_react_turn(
            "اقفل الجهاز",
            la.AgentTurnResult(
                interrupted=True,
                interrupt_payload={"tool": "system_power", "action": "shutdown"},
                thread_id="t-pwr",
            ),
        )
        self.assertEqual(ctrl.state, State.CONFIRMING)
        self.assertTrue(spoken and "تَشْغِيلِ الْجِهَازِ" in spoken[0])

        # 3. Audio percent normalization accepts both 0..100 and legacy 0.0..1.0
        self.assertEqual(_normalize_percent(50), 50)
        self.assertEqual(_normalize_percent(0.2), 20)
        self.assertEqual(_normalize_percent(None, default=10), 10)
        self.assertIn("Error:", audio_media("volume_set"))

        # 4. System status reports live metrics without crashing on missing BAT0
        status_out = system_settings("system_status")
        self.assertIn("Battery:", status_out)
        self.assertIn("CPU:", status_out)
        self.assertIn("Wi-Fi:", status_out)

        # 5. desktop_app close safely handles unknown/non-running app without killing GENO
        close_res = linux_app_controller("nonexistent_test_app_xyz_999", action="close")
        self.assertIn("does not appear to be running", close_res)

    def test_ollama_hardware_adaptive_gpu_and_cpu_model_selection(self) -> None:
        from agent.Ollama_model_detection import ModelManager
        from local_models import CURATED_LOCAL_LLMS

        mm = ModelManager()
        pool = list(CURATED_LOCAL_LLMS) + ["gemma3:4b"]

        # 1. Standard 16GB CPU-only laptop -> picks fast Arabic+tool qwen2.5:3b (NEVER gemma3:4b or slow qwen3:4b)
        cpu_mid = mm.select_candidates(
            {"ram_total_gb": 16, "ram_available_gb": 9, "disk_free_gb": 20, "cpu_cores_physical": 4,
             "usable_gpu_count": 0, "effective_vram_free_gb": 0, "effective_vram_total_gb": 0},
            models=pool,
        )
        self.assertEqual(cpu_mid[0]["model_name"], "qwen2.5:3b")
        self.assertEqual(cpu_mid[0]["expected_execution_mode"], "CPU Only")
        self.assertNotEqual(cpu_mid[0]["model_name"], "gemma3:4b")

        # 2. Low-RAM 6GB CPU laptop -> qwen2.5:1.5b
        cpu_low = mm.select_candidates(
            {"ram_total_gb": 6, "ram_available_gb": 3.2, "disk_free_gb": 10, "cpu_cores_physical": 2,
             "usable_gpu_count": 0, "effective_vram_free_gb": 0, "effective_vram_total_gb": 0},
            models=pool,
        )
        self.assertEqual(cpu_low[0]["model_name"], "qwen2.5:1.5b")

        # 3. 8GB GPU (RTX 4060) -> qwen2.5:7b in Full GPU mode
        gpu_8 = mm.select_candidates(
            {"ram_total_gb": 16, "ram_available_gb": 10, "disk_free_gb": 40, "cpu_cores_physical": 6,
             "usable_gpu_count": 1, "effective_vram_free_gb": 7.5, "effective_vram_total_gb": 8.0},
            models=pool,
        )
        self.assertEqual(gpu_8[0]["model_name"], "qwen2.5:7b")
        self.assertEqual(gpu_8[0]["expected_execution_mode"], "Full GPU")

        # 4. 12GB GPU (RTX 3060/4070) -> 12B-14B tier in Full GPU mode
        gpu_12 = mm.select_candidates(
            {"ram_total_gb": 32, "ram_available_gb": 20, "disk_free_gb": 60, "cpu_cores_physical": 8,
             "usable_gpu_count": 1, "effective_vram_free_gb": 11.4, "effective_vram_total_gb": 12.0},
            models=pool,
        )
        self.assertIn(gpu_12[0]["model_name"], ("qwen2.5:14b", "mistral-nemo:12b"))
        self.assertEqual(gpu_12[0]["expected_execution_mode"], "Full GPU")

        # 5. 24GB GPU (RTX 4090) -> 24B-32B workstation tier in Full GPU mode
        gpu_24 = mm.select_candidates(
            {"ram_total_gb": 64, "ram_available_gb": 48, "disk_free_gb": 100, "cpu_cores_physical": 16,
             "usable_gpu_count": 1, "effective_vram_free_gb": 23.0, "effective_vram_total_gb": 24.0},
            models=pool,
        )
        self.assertIn(gpu_24[0]["model_name"], ("qwen2.5:32b", "mistral-small3.1:24b"))
        self.assertEqual(gpu_24[0]["expected_execution_mode"], "Full GPU")

    def test_gemini_thought_signature_and_typed_language_resolution(self) -> None:
        import json as _json
        import httpx2
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
        from langchain_openai import ChatOpenAI
        from agent.controller import GenoController
        from agent.langchain_agent import _build_gemini_http_client
        from config import Config

        seen_reqs = []

        def _handler(req: httpx2.Request) -> httpx2.Response:
            body = _json.loads(req.content.decode("utf-8"))
            seen_reqs.append(body)
            if len(seen_reqs) == 1:
                return httpx2.Response(
                    200,
                    headers={"content-type": "application/json"},
                    json={
                        "id": "cmpl-1",
                        "object": "chat.completion",
                        "created": 1700000000,
                        "model": "gemini-3.5-flash-lite",
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_gem_01",
                                            "type": "function",
                                            "function": {"name": "browser", "arguments": '{"action":"open"}'},
                                            "extra_content": {"google": {"thought_signature": "SIG_XYZ_777"}},
                                        }
                                    ],
                                },
                            }
                        ],
                    },
                )
            return httpx2.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "id": "cmpl-2",
                    "object": "chat.completion",
                    "created": 1700000001,
                    "model": "gemini-3.5-flash-lite",
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Done"}}],
                },
            )

        client = _build_gemini_http_client(transport=httpx2.MockTransport(_handler))
        llm = ChatOpenAI(
            model="gemini-3.5-flash-lite",
            api_key="test",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            http_client=client,
        )
        ai1 = llm.invoke([HumanMessage(content="Open YouTube")])
        ai1_plus = AIMessage(
            content="",
            tool_calls=[
                ai1.tool_calls[0],
                {"id": "call_uncached_02", "name": "browser", "args": {"action": "explore"}, "type": "tool_call"},
            ],
        )
        ai2 = llm.invoke(
            [
                HumanMessage(content="Open YouTube"),
                ai1_plus,
                ToolMessage(content="Opened", tool_call_id="call_gem_01", name="browser"),
                ToolMessage(content="", tool_call_id="call_uncached_02", name="browser"),
            ]
        )
        self.assertEqual(ai2.content, "Done")
        asst_msg = [m for m in seen_reqs[1]["messages"] if m.get("role") == "assistant"][0]
        self.assertEqual(asst_msg["tool_calls"][0]["extra_content"]["google"]["thought_signature"], "SIG_XYZ_777")
        self.assertEqual(
            asst_msg["tool_calls"][1]["extra_content"]["google"]["thought_signature"],
            "skip_thought_signature_validator",
        )
        tool_msgs = [m for m in seen_reqs[1]["messages"] if m.get("role") == "tool"]
        self.assertEqual(tool_msgs[1]["content"], "OK")

        # Typed English command must resolve to English even when voice STT preference is locked to Arabic
        from unittest.mock import patch as _patch

        ctrl = GenoController(Config(), parser=None, registry=None, on_result=lambda *a, **k: None)  # type: ignore[arg-type]
        with _patch("database.db_manager.DatabaseManager.is_connected", return_value=True), _patch(
            "database.user_preference.UserPreferenceManager.get_value", return_value="ar"
        ):
            self.assertEqual(ctrl._resolve_active_language("What time is it?", is_typed=True), "en")
            self.assertEqual(ctrl._resolve_active_language("Read this screen", is_typed=True), "en")
            self.assertEqual(ctrl._resolve_active_language("افتح كروم", is_typed=True), "ar")
            self.assertEqual(ctrl._resolve_active_language("What time is it?", is_typed=False), "ar")


if __name__ == "__main__":
    unittest.main()
