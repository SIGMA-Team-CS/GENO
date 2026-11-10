"""Tests for action modules (subprocess is mocked)."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from geno.actions import apps, audio, media, system
from geno.actions.apps import open_app, close_app
from geno.actions.audio import set_volume, adjust_volume, set_mute, get_volume
from geno.actions.media import media_command
from geno.actions.system import notify, clipboard_write, clipboard_read, lock_screen, get_time


class _FakeModule:
    pass


class TestApps(unittest.TestCase):
    def setUp(self):
        self.entries = [
            type("E", (), {"desktop_id": "firefox.desktop", "path": "/usr/share/applications/firefox.desktop", "name": "Firefox Web Browser", "exec_name": "firefox"}),
        ]

    @patch("geno.actions.apps.shell")
    @patch("geno.actions.apps.gnome")
    def test_open_app_found(self, gnome_mock, shell_mock):
        gnome_mock.find_desktop_entry.return_value = self.entries[0]
        gnome_mock.launch_desktop_entry.return_value = True
        result = open_app("firefox")
        self.assertTrue(result.success)
        gnome_mock.launch_desktop_entry.assert_called_once_with(self.entries[0])

    @patch("geno.actions.apps.shell")
    @patch("geno.actions.apps.gnome")
    def test_open_app_not_found(self, gnome_mock, shell_mock):
        gnome_mock.find_desktop_entry.return_value = None
        shell_mock.tool_exists.return_value = False
        result = open_app("no such app xyzzy")
        self.assertFalse(result.success)

    @patch("geno.actions.apps.shell")
    @patch("geno.actions.apps.gnome")
    def test_close_app(self, gnome_mock, shell_mock):
        gnome_mock.find_desktop_entry.return_value = None
        shell_mock.run.return_value.returncode = 0
        result = close_app("firefox")
        self.assertTrue(result.success)
        shell_mock.run.assert_called_once()

    @patch("geno.actions.apps.shell")
    @patch("geno.actions.apps.gnome")
    def test_close_app_protected(self, gnome_mock, shell_mock):
        gnome_mock.find_desktop_entry.return_value = None
        result = close_app("systemd")
        self.assertFalse(result.success)
        shell_mock.run.assert_not_called()


class TestAudio(unittest.TestCase):
    @patch("geno.actions.audio.shell")
    def test_set_volume_wpctl(self, shell_mock):
        shell_mock.tool_exists.side_effect = lambda name: name == "wpctl"
        shell_mock.run.return_value.returncode = 0
        result = set_volume(42)
        self.assertTrue(result.success)

    @patch("geno.actions.audio.shell")
    def test_adjust_volume_down(self, shell_mock):
        shell_mock.tool_exists.side_effect = lambda name: name == "amixer"
        shell_mock.run.side_effect = [
            type("R", (), {"ok": True, "stdout": "[50%]\n", "stderr": ""})(),
            type("R", (), {"ok": True, "stdout": "", "stderr": ""})(),
        ]
        result = adjust_volume(-10)
        self.assertTrue(result.success)

    @patch("geno.actions.audio.shell")
    def test_get_volume(self, shell_mock):
        shell_mock.tool_exists.side_effect = lambda name: name == "amixer"
        shell_mock.run.return_value = type("R", (), {"ok": True, "stdout": "[75%] [off]\n", "stderr": ""})()
        result = get_volume()
        self.assertTrue(result.success)
        self.assertTrue(result.data["muted"])

    @patch("geno.actions.audio.shell")
    def test_set_mute(self, shell_mock):
        shell_mock.tool_exists.side_effect = lambda name: name == "amixer"
        shell_mock.run.return_value = type("R", (), {"ok": True, "stdout": "", "stderr": ""})()
        result = set_mute(True)
        self.assertTrue(result.success)


class TestMedia(unittest.TestCase):
    @patch("geno.actions.media.shell")
    @patch("geno.actions.media.gnome")
    def test_media_command_playerctl(self, gnome_mock, shell_mock):
        shell_mock.tool_exists.side_effect = lambda name: name == "playerctl"
        shell_mock.run.return_value = type("R", (), {"ok": True, "stdout": "", "stderr": ""})()
        result = media_command("play")
        self.assertTrue(result.success)
        gnome_mock.pick_mpris_player.assert_not_called()

    @patch("geno.actions.media.shell")
    @patch("geno.actions.media.gnome")
    def test_media_command_no_player(self, gnome_mock, shell_mock):
        shell_mock.tool_exists.return_value = False
        gnome_mock.pick_mpris_player.return_value = None
        result = media_command("pause")
        self.assertFalse(result.success)


class TestSystem(unittest.TestCase):
    @patch("geno.actions.system.shell")
    def test_notify(self, shell_mock):
        shell_mock.tool_exists.return_value = True
        shell_mock.run.return_value = type("R", (), {"ok": True, "stdout": "", "stderr": ""})()
        result = notify("hello")
        self.assertTrue(result.success)

    @patch("geno.actions.system.shell")
    def test_clipboard_write(self, shell_mock):
        shell_mock.tool_exists.return_value = True
        shell_mock.run.return_value = type("R", (), {"ok": True, "stdout": "", "stderr": ""})()
        result = clipboard_write("abc")
        self.assertTrue(result.success)
        shell_mock.run.assert_called_once()
        self.assertEqual(shell_mock.run.call_args[1]["input_text"], "abc")

    @patch("geno.actions.system.shell")
    def test_clipboard_read_empty(self, shell_mock):
        shell_mock.tool_exists.side_effect = lambda name: name == "wl-paste"
        shell_mock.run.return_value = type("R", (), {"ok": True, "stdout": "", "stderr": ""})()
        result = clipboard_read()
        self.assertTrue(result.success)
        self.assertEqual(result.data["text"], "")

    @patch("geno.actions.system.shell")
    def test_lock_screen(self, shell_mock):
        shell_mock.tool_exists.return_value = False
        result = lock_screen()
        self.assertFalse(result.success)


    @patch("geno.actions.system.shell")
    def test_notify_with_body_kwarg(self, shell_mock):
        shell_mock.tool_exists.return_value = True
        shell_mock.run.return_value = type("R", (), {"ok": True, "stdout": "", "stderr": ""})()
        result = notify(body="dinner is ready", title="Geno")
        self.assertTrue(result.success)

    def test_get_time(self):
        result = get_time()
        self.assertTrue(result.success)
        self.assertIn("time", result.data)


if __name__ == "__main__":
    unittest.main()
