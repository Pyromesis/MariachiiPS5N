#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Save backup and restore using only a disposable directory and a fake FTP server."""
import contextlib
import ftplib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import backup_saves as backup


class FakeFTP:
    def __init__(self, root):
        self.root = root
        self.fault = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def connect(self, *args, **kwargs):
        pass

    def login(self):
        pass

    def path(self, name):
        path = self.root / name.removeprefix("/")
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("outside fixture")
        return path

    def retrlines(self, command, emit):
        verb, name = command.split(" ", 1)
        assert verb == "LIST"
        if self.fault == "list" and name.endswith("/save"):
            raise ftplib.error_temp("450 failed listing")
        for item in self.path(name).iterdir():
            kind = "d" if item.is_dir() else "-"
            emit(f"{kind}rwxr-xr-x 1 owner group {item.stat().st_size} Nov 13 16:42 {item.name}")
        if self.fault == "malformed":
            emit("incomplete entry")
        if self.fault == "outside":
            emit("-rw-r----- 1 owner group 8 Nov 13 16:42 ../unexpected")

    def retrbinary(self, command, emit):
        verb, name = command.split(" ", 1)
        assert verb == "RETR"
        if self.fault == "read" and name.endswith("/progress"):
            raise ftplib.error_temp("450 transfer failed")
        data = self.path(name).read_bytes()
        emit(data[:3])
        if self.fault != "short" and len(data) > 3:
            emit(data[3:])
        if self.fault == "changed" and name.endswith("/progress"):
            self.path(name).write_bytes(b"changed!")
            self.fault = None

    def storbinary(self, command, source):
        verb, name = command.split(" ", 1)
        assert verb == "STOR"
        data = source.read()
        self.path(name).write_bytes(data[:-1] if self.fault == "upload" else data)

    def rename(self, old, new):
        if self.fault == "rename" and new == "/test/profiles/2/save":
            self.fault = None
            raise ftplib.error_temp("450 cannot install")
        self.path(old).rename(self.path(new))

    def mkd(self, name):
        self.path(name).mkdir()

    def delete(self, name):
        self.path(name).unlink()

    def rmd(self, name):
        self.path(name).rmdir()


class SessionOrderTest(unittest.TestCase):
    def test_local_backup_precedes_network_flush(self):
        main = (Path(__file__).resolve().parents[1] / "src/main.cpp").read_text(encoding="utf-8")
        start = main.index("run_ok = RunLiveTitleBringUp(")
        close = main.index("mem->Shutdown();", start)
        before_restart = main[close:main.index("soft_restart_active = true;", close)]
        self.assertEqual(before_restart.count("BackUpAfterPlay("), 1)
        self.assertIn("if (run_ok && played && !soft_restart)", before_restart)
        backup = before_restart.index("BackUpAfterPlay(")
        self.assertNotIn("CountPendingCrashes(", before_restart)
        for call in ("LoadTesterConfig(", "UploadPendingCrashes("):
            self.assertLess(backup, before_restart.index(call), call)
        self.assertIn("if (!soft_restart)", before_restart[backup:])
        self.assertIn("elapsed_ms < kHomeFlushBudgetMs", before_restart[backup:])
        self.assertIn("kHomeFlushBudgetMs - static_cast<uint32_t>(elapsed_ms)", before_restart[backup:])


class BackupTest(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.ftp = FakeFTP(tmp / "server")
        self.data = self.ftp.root / "test"
        self.output = tmp / "copies"
        self.latest = self.output / "latest"
        self.enterContext(mock.patch.object(backup.ps5_lock, "LOCK_PATH", tmp / "fake.lock"))
        self.idle = self.enterContext(mock.patch.object(backup, "require_idle"))
        self.enterContext(mock.patch.object(backup.ftplib, "FTP", return_value=self.ftp))
        self.enterContext(mock.patch.object(backup, "DEFAULT_BACKUP_ROOT", self.output))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        for parent in (self.data, self.data / "profiles/2"):
            (parent / "save/empty").mkdir(parents=True)
            (parent / "save/progress").write_bytes(b"progress")
            (parent / "quick").mkdir()
            (parent / "quick/slot.sol").write_bytes(b"optional")
        (self.data / "config.ini").write_bytes(b"profile=2\n")
        self.args = SimpleNamespace(host="fixture", port=0, remote_root="/test", out="", profile=None,
                                    include_quick=False, source=str(self.latest), include_config=False)

    def test_failed_transfer_preserves_latest(self):
        self.assertEqual(backup.cmd_backup(self.args), 0)
        previous = self.latest.resolve(strict=True)
        for fault in ("list", "read", "short", "malformed", "outside", "changed"):
            with self.subTest(fault=fault):
                self.ftp.fault = fault
                self.assertNotEqual(backup.cmd_backup(self.args), 0)
                self.assertEqual(self.latest.resolve(strict=True), previous)
                self.assertEqual((previous / "save/progress").read_bytes(), b"progress")

    def test_optional_coverage_and_verified_restore(self):
        self.assertEqual(backup.cmd_backup(self.args), 0)
        self.assertFalse((self.latest / "quick").exists())
        self.assertTrue((self.latest / "profiles/2/save/empty").is_dir())
        self.args.include_quick = True
        self.assertEqual(backup.cmd_backup(self.args), 0)
        self.assertEqual((self.latest / "profiles/2/quick/slot.sol").read_bytes(), b"optional")
        for parent in (self.data, self.data / "profiles/2"):
            (parent / "save/progress").write_bytes(b"newer")
            (parent / "save/extra").write_bytes(b"stale")
        for fault in ("upload", "rename"):
            self.ftp.fault = fault
            self.assertNotEqual(backup.cmd_restore(self.args), 0)
            for parent in (self.data, self.data / "profiles/2"):
                self.assertEqual((parent / "save/progress").read_bytes(), b"newer")
        self.ftp.fault = None
        self.assertEqual(backup.cmd_restore(self.args), 0)
        for parent in (self.data, self.data / "profiles/2"):
            self.assertEqual((parent / "save/progress").read_bytes(), b"progress")
            self.assertFalse((parent / "save/extra").exists())

    def test_wrong_hash_rejected_before_restore(self):
        self.assertEqual(backup.cmd_backup(self.args), 0)
        (self.latest / "save/progress").write_bytes(b"corrupt!")
        self.assertNotEqual(backup.cmd_restore(self.args), 0)
        self.assertEqual((self.data / "save/progress").read_bytes(), b"progress")

    def test_select_one_profile(self):
        config = self.data / "profiles/2/config.ini"
        config.write_bytes(b"profile=2\n")
        self.args.profile = [2]
        self.assertEqual(backup.cmd_backup(self.args), 0)
        self.assertFalse((self.latest / "save").exists())
        self.assertTrue((self.latest / "profiles/2/save/progress").exists())
        self.assertTrue((self.latest / "profiles/2/config.ini").exists())
        self.assertFalse((self.latest / "config.ini").exists())
        self.args.profile = [0]
        self.assertNotEqual(backup.cmd_restore(self.args), 0)
        self.args.profile = [2]
        self.args.include_config = True
        config.write_bytes(b"newer")
        (self.data / "save/progress").write_bytes(b"primary")
        (self.data / "profiles/2/save/progress").write_bytes(b"secondary")
        self.assertEqual(backup.cmd_restore(self.args), 0)
        self.assertEqual((self.data / "save/progress").read_bytes(), b"primary")
        self.assertEqual((self.data / "profiles/2/save/progress").read_bytes(), b"progress")
        self.assertEqual(config.read_bytes(), b"profile=2\n")

    def test_missing_selected_directory_preserves_latest(self):
        self.assertEqual(backup.cmd_backup(self.args), 0)
        previous = self.latest.resolve(strict=True)
        self.args.profile = [0, 2]
        (self.data / "profiles/2/save").rename(self.data / "profiles/2/original")
        self.assertNotEqual(backup.cmd_backup(self.args), 0)
        self.assertEqual(self.latest.resolve(strict=True), previous)

    def test_interrupted_transactions_are_not_portable(self):
        self.args.include_quick = True
        self.assertEqual(backup.cmd_backup(self.args), 0)
        previous = self.latest.resolve(strict=True)
        (self.data / "save/progress").write_bytes(b"newer")
        for marker in ("save/000000000000000B.creating", "profiles/2/save/000000000000000B.replacing",
                       "quick/000000000000000B/resume.sol.replacing", "quick/000000000000000B/pending_load",
                       "profiles/2/quick/000000000000000B/restoring"):
            with self.subTest(marker=marker):
                path = self.data / marker
                path.parent.mkdir(parents=True, exist_ok=True)
                if "." in path.name:
                    path.mkdir()
                else:
                    path.write_bytes(b"pending")
                self.assertNotEqual(backup.cmd_backup(self.args), 0)
                self.assertEqual(self.latest.resolve(strict=True), previous)
                self.assertNotEqual(backup.cmd_restore(self.args), 0)
                self.assertEqual((self.data / "save/progress").read_bytes(), b"newer")
                self.assertTrue(path.exists())
                if path.is_dir():
                    path.rmdir()
                else:
                    path.unlink()

    def test_occupied_before_publish(self):
        self.assertEqual(backup.cmd_backup(self.args), 0)
        (self.data / "save/progress").write_bytes(b"preserve")
        self.idle.side_effect = [None, backup.ps5_lock.ConsoleOccupied("busy")]
        self.assertNotEqual(backup.cmd_restore(self.args), 0)
        self.assertEqual((self.data / "save/progress").read_bytes(), b"preserve")

    def test_failed_rename_and_lost_reply_restore_prior_data(self):
        self.args.profile = [0]
        self.args.include_config = True
        self.assertEqual(backup.cmd_backup(self.args), 0)
        previous = self.latest.resolve(strict=True)
        (self.data / "config.ini").write_bytes(b"keep this configuration")
        (self.data / "save/progress").write_bytes(b"latest progress")
        current = {name: backup.local_tree(self.data / name) for name in ("save", "config.ini")}
        rename = self.ftp.rename
        for completed in (False, True):
            for step in range(1, 5):
                with self.subTest(completed=completed, step=step):
                    operations = []

                    def interrupted(old, new):
                        operations.append((old, new))
                        if len(operations) != step or completed:
                            rename(old, new)
                        if len(operations) == step:
                            raise ftplib.error_temp("450 operation interrupted")

                    with mock.patch.object(self.ftp, "rename", interrupted):
                        self.assertNotEqual(backup.cmd_restore(self.args), 0)
                    self.assertGreaterEqual(len(operations), step)
                    self.assertEqual(self.latest.resolve(strict=True), previous)
                    self.assertEqual({name: backup.local_tree(self.data / name) for name in current}, current)

    def test_unreachable_after_rename_retains_original_for_recovery(self):
        self.args.profile = [0]
        self.assertEqual(backup.cmd_backup(self.args), 0)
        (self.data / "save/progress").write_bytes(b"newer")
        rename = self.ftp.rename
        parked = []

        def disconnected(old, new):
            rename(old, new)
            parked.append(new)
            self.ftp.retrlines = mock.Mock(side_effect=ConnectionResetError("disconnected"))
            raise ConnectionResetError("reply lost")

        self.ftp.rename = disconnected
        with contextlib.redirect_stderr(io.StringIO()) as output:
            self.assertNotEqual(backup.cmd_restore(self.args), 0)
        self.assertEqual(len(parked), 1)
        self.assertIn("Recovery required", output.getvalue())
        self.assertIn(parked[0], output.getvalue())
        self.assertEqual((self.ftp.path(parked[0]) / "progress").read_bytes(), b"newer")

    def test_unexpected_live_file_is_not_replaced_during_rollback(self):
        self.args.profile = [0]
        self.args.include_config = True
        self.assertEqual(backup.cmd_backup(self.args), 0)
        config = self.data / "config.ini"
        config.write_bytes(b"newer")
        rename = self.ftp.rename

        def unexpected(old, new):
            rename(old, new)
            if new == "/test/config.ini":
                config.write_bytes(b"profile=4\n")  # Same size as the uploaded file.
                raise ftplib.error_temp("450 lost reply")

        self.ftp.rename = unexpected
        with contextlib.redirect_stderr(io.StringIO()) as output:
            self.assertNotEqual(backup.cmd_restore(self.args), 0)
        self.assertEqual(config.read_bytes(), b"profile=4\n")
        self.assertEqual([p.read_bytes() for p in self.data.glob("config.ini.previous-*")], [b"newer"])
        self.assertIn("Recovery required", output.getvalue())


if __name__ == "__main__":
    unittest.main()
