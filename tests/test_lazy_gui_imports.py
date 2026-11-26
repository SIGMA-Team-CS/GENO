"""Regression tests for lazy GUI automation imports and optional Dogtail/Ponytail dependencies."""

from __future__ import annotations

import builtins
import importlib
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


class TestLazyGuiImports(unittest.TestCase):
    def test_importing_mcp_and_core_tools_does_not_import_dogtail_or_ponytail(self) -> None:
        """Importing core tools and GUI modules in a fresh Python process must not load dogtail or ponytail."""
        code = f"""
import sys
sys.path.insert(0, {str(SRC_DIR)!r})
from tools.web_app_controller import web_app_controller
from tools.web_search import web_search
from tools.window_and_display import window_and_display
from tools.dvice_status import get_system_status, media_control, connectivity_control, clipboard_manager
from tools.firefox_controller import firefox_controller
from tools.reminder_tool import reminder_tool
from tools.run_shell_script import run_shell_script
from tools.basic_actions import Basic_Actions
from tools.analyze_app_support import analyze_app_support
from tools.linux_app_controller import linux_app_controller

loaded = [m for m in sys.modules if m == "dogtail" or m.startswith("dogtail.") or m == "ponytail" or m.startswith("ponytail.")]
assert not loaded, f"Unexpectedly loaded GUI modules at import time: {{loaded}}"
print("CLEAN_IMPORT_OK")
"""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("CLEAN_IMPORT_OK", proc.stdout)

    def test_clean_environment_without_dogtail_imports_and_reports_helpful_error(self) -> None:
        """When dogtail is unavailable, importing tools succeeds and invoking GUI automation returns a clear error."""
        code = f"""
import builtins
import sys
sys.path.insert(0, {str(SRC_DIR)!r})

real_import = builtins.__import__
def block_dogtail(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "dogtail" or name.startswith("dogtail."):
        raise ModuleNotFoundError("No module named 'dogtail'")
    return real_import(name, globals, locals, fromlist, level)

builtins.__import__ = block_dogtail

from tools.web_app_controller import web_app_controller
from tools.web_search import web_search
from tools.window_and_display import window_and_display
from tools.analyze_app_support import analyze_app_support
from tools.linux_app_controller import linux_app_controller

res_list = linux_app_controller("", "list_apps")
assert "dogtail" in res_list.lower() and "geno[gui]" in res_list, f"Unexpected list_apps message: {{res_list}}"

res_analyze = analyze_app_support("nonexistent_app_xyz_123")
assert "dogtail" in res_analyze.lower() and "geno[gui]" in res_analyze, f"Unexpected analyze message: {{res_analyze}}"
print("MISSING_DOGTAIL_HANDLED_OK")
"""
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
        self.assertIn("MISSING_DOGTAIL_HANDLED_OK", proc.stdout)

    def test_gui_automation_initializes_dependencies_only_when_invoked(self) -> None:
        """Verify linux_app_controller and analyze_app_support lazily invoke _load_dogtail_root / _load_dogtail_rawinput."""
        import tools.analyze_app_support as aas
        import tools.linux_app_controller as lac

        fake_app = MagicMock()
        fake_app.name = "gnome-calculator"
        fake_root = MagicMock()
        fake_root.applications.return_value = [fake_app]

        with patch.object(lac, "_load_dogtail_root", return_value=fake_root) as mock_root:
            out = lac.linux_app_controller("", "list_apps")
            self.assertEqual(mock_root.call_count, 1)
            self.assertIn("gnome-calculator", out)

        fake_key_combo = MagicMock()
        fake_type_text = MagicMock()
        with (
            patch.object(lac, "_load_dogtail_root", return_value=fake_root),
            patch.object(
                lac,
                "_load_dogtail_rawinput",
                return_value=(fake_key_combo, fake_type_text),
            ) as mock_raw,
        ):
            out = lac.linux_app_controller(
                "gnome-calculator",
                "press_key",
                text_data="Return",
            )
            self.assertEqual(mock_raw.call_count, 1)
            fake_key_combo.assert_called_once_with("Return")
            self.assertIn("Successfully pressed shortcut: Return", out)

        with patch.object(aas, "_load_dogtail_root", return_value=fake_root) as mock_aas_root:
            out = aas.analyze_app_support("calculator")
            self.assertGreaterEqual(mock_aas_root.call_count, 1)
            self.assertIn("supports AT-SPI2", out)


if __name__ == "__main__":
    unittest.main()
