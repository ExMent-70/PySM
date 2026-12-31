"""Проверки защиты открытого сеанса без запуска и завершения Photoshop."""

from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts.Photoshop.ps_photoshop_close import run_ps_photoshop_close as script


class WindowGuardTests(unittest.TestCase):
    """Проверяет обработку окон Windows без доступа к рабочему столу."""

    def setUp(self):
        self.gui = Mock()
        self.process = Mock()
        self.sessions = Mock()
        self.enterContext(patch.object(script.sys, "platform", "win32"))
        self.enterContext(patch.dict("sys.modules", {
            "win32gui": self.gui,
            "win32process": self.process,
            "win32ts": self.sessions,
        }))
        self.sessions.ProcessIdToSessionId.return_value = 1

    def test_only_visible_windows_of_the_target_process_block_kill(self):
        def enumerate_windows(callback, data):
            for hwnd in (10, 20, 30):
                callback(hwnd, data)

        self.gui.EnumWindows.side_effect = enumerate_windows
        self.gui.IsWindowVisible.side_effect = lambda hwnd: hwnd != 10
        self.process.GetWindowThreadProcessId.side_effect = lambda hwnd: (1, hwnd + 100)
        self.assertFalse(script.has_visible_window(110))
        self.assertFalse(script.has_visible_window(199))
        self.assertTrue(script.has_visible_window(120))

    def test_other_session_blocks_kill_before_listing_windows(self):
        self.sessions.ProcessIdToSessionId.side_effect = [2, 1]
        proc = Mock(pid=101)
        self.assertFalse(script.force_kill_photoshop([proc]))
        self.gui.EnumWindows.assert_not_called()
        proc.kill.assert_not_called()


class ForceKillTests(unittest.TestCase):
    """Проверяет решение о принудительном завершении после запроса выхода."""

    def setUp(self):
        self.proc = Mock(pid=101)
        self.proc.is_running.return_value = True
        self.config = SimpleNamespace(force_kill=True)
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(script, "get_config", return_value=self.config))
        self.find = self.enterContext(
            patch.object(script, "find_photoshop_processes", return_value=[self.proc])
        )
        self.request = self.enterContext(
            patch.object(script, "close_photoshop_via_api", return_value=True)
        )
        self.wait = self.enterContext(
            patch.object(script, "wait_photoshop_closed", return_value=False)
        )
        self.visible = self.enterContext(
            patch.object(script, "has_visible_window", return_value=True)
        )

    def assert_exit(self, expected):
        with self.assertRaises(SystemExit) as result:
            script.main()
        self.assertEqual(result.exception.code, expected)

    def test_timeout_after_cancel_with_main_window_open(self):
        self.assert_exit(1)
        self.visible.assert_called_once_with(101)
        self.proc.kill.assert_not_called()

    def test_api_failure_with_confirmation_open(self):
        self.request.return_value = False
        self.assert_exit(1)
        self.proc.kill.assert_not_called()

    def test_window_check_failure_blocks_kill(self):
        self.visible.side_effect = OSError("desktop unavailable")
        self.assert_exit(1)
        self.proc.kill.assert_not_called()

    def test_background_process_can_be_terminated(self):
        self.visible.return_value = False
        self.wait.side_effect = [False, True]
        self.assert_exit(0)
        self.proc.kill.assert_called_once_with()

    def test_restarted_process_is_not_targeted(self):
        self.proc.is_running.return_value = False
        replacement = Mock(pid=102)
        self.find.side_effect = [[self.proc], [replacement]]
        self.assert_exit(1)
        self.proc.kill.assert_not_called()
        replacement.kill.assert_not_called()

    def test_force_disabled(self):
        self.config.force_kill = False
        self.assert_exit(1)
        self.visible.assert_not_called()
        self.proc.kill.assert_not_called()

    def test_normal_exit(self):
        self.wait.return_value = True
        self.assert_exit(0)
        self.proc.kill.assert_not_called()

    def test_not_running(self):
        self.find.return_value = []
        self.assert_exit(0)
        self.request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
