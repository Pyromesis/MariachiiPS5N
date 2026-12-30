#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Multiprocess PS5 coordination tests. Private lock files and no network."""
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import ps5_lock


TOOLS = Path(__file__).resolve().parent
PYTHON = [sys.executable, "-B"]
CLI = [*PYTHON, "-c", "import ps5_lock; raise SystemExit(ps5_lock.main())"]


class ReservationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.lock = self.tmp / "test.lock"
        self.enterContext(mock.patch.object(ps5_lock, "LOCK_PATH", self.lock))
        # Also redirect imported tools in child and grandchild interpreters.
        (self.tmp / "sitecustomize.py").write_text("""
import ps5_lock, sys
from pathlib import Path
ps5_lock.LOCK_PATH = Path(__file__).with_name("test.lock")
def local_only(event, args):
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise AssertionError("No network during PS5 tool tests")
sys.addaudithook(local_only)
""")
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("MARIACHII_")}
        self.env.update(PYTHONPATH=os.pathsep.join(map(str, [self.tmp, TOOLS])),
                        PYTHONDONTWRITEBYTECODE="1", PS5_HOST="127.0.0.1",
                        MARIACHII_QA_DIR=str(self.tmp / "qa"))
        self.enterContext(mock.patch.dict(os.environ, self.env, clear=True))

    def invoke(self, *cmd, **kwargs):
        return subprocess.run(cmd, capture_output=True, text=True, cwd=self.tmp,
                              timeout=10, **kwargs)

    def start(self, *cmd, **kwargs):
        child = subprocess.Popen(cmd, cwd=self.tmp, text=True, stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kwargs)
        def finish():
            if child.poll() is None:
                child.kill()
            child.communicate(timeout=5)
        self.addCleanup(finish)
        return child

    def line(self, stream):
        self.assertTrue(select.select([stream], [], [], 5)[0], "child did not report in time")
        return stream.readline().strip()

    def test_status_owner_and_forced_exit(self):
        self.assertEqual(ps5_lock.status(), {"busy": False})
        self.assertFalse(self.lock.exists())
        p = self.start(*CLI, "run", "--owner", "Gemini", "--purpose", "matrix", "--",
                       *PYTHON, "-c", "print('ready',flush=True); input()", "private-argument")
        self.assertEqual(self.line(p.stdout), "ready")
        info = json.loads(self.invoke(*CLI, "status", "--json").stdout)
        self.assertEqual((info["busy"], info["pid"], info["owner"]), (True, p.pid, "Gemini"))
        self.assertNotIn("private-argument", self.lock.read_text())
        for wait in ("0", "0.05"):
            blocked = self.invoke(*CLI, "run", "--owner", "Gemini", "--wait", wait,
                                  "--", "touch", "must-not-run")
            self.assertEqual(blocked.returncode, 75, blocked.stderr)
            self.assertIn("purpose=matrix", blocked.stderr)
        self.assertFalse((self.tmp / "must-not-run").exists())
        p.kill()
        p.wait(timeout=5)
        self.assertEqual(ps5_lock.status(), {"busy": False})
        self.assertEqual(self.invoke(*CLI, "run", "--", "sh", "-c", "exit 42").returncode, 42)

    def test_bounded_handoff_and_build_pin(self):
        binary = self.tmp / "eboot.bin"
        binary.write_bytes(b"first")
        for change in (False, True):
            with self.subTest(change=change), ps5_lock.session("matrix", owner="Gemini"):
                p = self.start(*CLI, "run", "--owner", "Codex", "--wait", "5", "--eboot", binary,
                               "--", *PYTHON, "-c", "import ps5_lock;print(ps5_lock.status()['owner'])")
                self.assertIn("owner=Gemini", self.line(p.stderr))
                if change:
                    binary.write_bytes(b"other")
            out, err = p.communicate(timeout=6)
            if change:
                self.assertNotEqual(p.returncode, 0)
                self.assertIn("changed while waiting", err)
                self.assertEqual(out, "")
            else:
                self.assertEqual((p.returncode, out.strip()), (0, "Codex"), err)

    def test_nested_processes_and_last_child_hold(self):
        with ps5_lock.session("parent") as fd:
            with ps5_lock.session("inner") as child_fd:
                self.assertEqual(fd, child_fd)
                p = self.start(*CLI, "run", "--", "bash", "-c",
                               'exec "$@"', "bash", *PYTHON, "-c",
                               "import ps5_lock as p\nwith p.session('child'):\n"
                               " print(p.status()['purpose'],flush=True); input()",
                               **ps5_lock.child_kwargs())
                self.assertEqual(self.line(p.stdout), "parent")
            self.assertTrue(ps5_lock.status()["busy"])
        self.assertEqual(self.invoke(*CLI, "run", "--", "true").returncode, 75)
        p.communicate("\n", timeout=5)
        self.assertEqual(p.returncode, 0)
        self.assertFalse(ps5_lock.status()["busy"])

    def test_label_and_wrong_descriptor_do_not_bypass_lock(self):
        with ps5_lock.session("owned", owner="same"), tempfile.TemporaryFile() as other:
            for fd in (other.fileno(), 9999999):
                env = {**self.env, ps5_lock._FD_ENV: str(fd)}
                r = self.invoke(*CLI, "run", "--owner", "same", "--", "true",
                                env=env, pass_fds=(other.fileno(),))
                self.assertEqual(r.returncode, 75, r.stderr)

    def test_invalid_lock_file_and_wait(self):
        for wait in ("nan", "inf", "-3"):
            self.assertEqual(self.invoke(*CLI, "run", "--wait", wait, "--", "true").returncode, 2)
        target = self.tmp / "keep"
        target.write_text("original")
        self.lock.symlink_to(target)
        self.assertNotEqual(self.invoke(*CLI, "run", "--", "true").returncode, 0)
        self.assertEqual(target.read_text(), "original")

    def test_error_cleanup_and_independent_host_work(self):
        with self.assertRaises(KeyboardInterrupt):
            with ps5_lock.session("active"):
                for tool, args in (("hot_lab", ["diagnose", "--log", "-"]),
                                   ("live_watch", ["diagnose", "--log", "-"]),
                                   ("debug_client", ["--help"]), ("console_matrix", ["--help"])):
                    r = self.invoke(*PYTHON, TOOLS / (tool + ".py"), *args, input="")
                    self.assertEqual(r.returncode, 0, r.stderr)
                raise KeyboardInterrupt
        self.assertFalse(ps5_lock.status()["busy"])

    def test_real_entry_points_refuse_contention_before_network(self):
        (self.tmp / "shots.log").write_text("saved /data/mariachii/shot_1.ppm\n")
        (self.tmp / "manifest.json").write_text(json.dumps(
            {"workloads": [{"id": "one", "rom": "one.nup"}]}))
        commands = [
            ("debug_client", "status"), ("debug_client", "quit"),
            ("hot_lab", "status"), ("hot_lab", "clear-caches"),
            ("live_watch", "launch", "one.nup"), ("live_watch", "diagnose"),
            ("live_watch", "navigate", "--steps", "A 120"),
            ("console_matrix", "run", "--manifest", "manifest.json"),
            ("backup_saves", "backup"), ("backup_saves", "restore", "."),
            ("pull_shots", "shots.log", "out"), ("pass_diff", "pull", "remote", "local"),
            ("pass_diff", "grab", "local"), ("mframe_bank", "capture", "one"),
            ("mframe_bank", "capture-seq", "one"),
            ("shader_corpus", "--bin", sys.executable, "harvest-ps5-cache"),
        ]
        with ps5_lock.session("another run", owner="Gemini"):
            for tool, *args in commands:
                with self.subTest(tool=tool, args=args):
                    r = self.invoke(*PYTHON, TOOLS / (tool + ".py"), *args)
                    self.assertEqual(r.returncode, 75, r.stderr)
                    self.assertIn("owner=Gemini", r.stderr)
            r = self.invoke(*PYTHON, TOOLS / "console_matrix.py", "run",
                            "--manifest", "manifest.json", "--dry-run")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertTrue(json.loads(r.stdout)["dry_run"])

    def test_launch_checks_identity_before_shutdown(self):
        title = "TEST00001"
        for after in ("ok running app=2 title=TEST00001", "ok idle", "err unknown"):
            with self.subTest(after=after):
                ctl = mock.Mock(side_effect=["ok idle", "ok launched TEST00001",
                                             "ok running app=1 title=TEST00001", after])
                app = ps5_lock.TitleSession(title, ctl)
                app.launch()
                if after == "ok idle":
                    self.assertEqual(app.close(), "ok idle")
                else:
                    with self.assertRaises(ps5_lock.ConsoleOccupied):
                        app.close()
                self.assertEqual([c.args[0] for c in ctl.call_args_list],
                                 ["status", "launch TEST00001", "status", "status"])

    def test_run_sh_protects_snapshot_deploy_and_shutdown(self):
        root = self.tmp / "fixture"
        tools = root / "tools"
        sdk = self.tmp / "PS5_Vulkan/tools"
        title = root / "dist/TEST00001"
        for d in (tools, sdk, title / "sce_sys", root / "platform/ps5/sce_sys"):
            d.mkdir(parents=True)
        for name in ("ps5_run.py", "run.sh"):
            (tools / name).symlink_to(TOOLS / name)
        (tools / "package_homebrew.py").write_text("print('TEST00001')\n")
        (title / "sce_sys/param.json").write_text("{}")
        (root / "platform/ps5/sce_sys/param.json").write_text("{}")
        binary = title / "eboot.bin"
        binary.write_bytes(b"original")
        (sdk / "deploy-title-folder.py").write_text("""
import ps5_lock, sys
from pathlib import Path
with ps5_lock.session('uploader'):
    assert ps5_lock.status()['owner'] == 'lead'
    staged = Path(sys.argv[-1]) / 'eboot.bin'
    Path('dist/TEST00001/eboot.bin').write_bytes(b'next')
    assert staged.read_bytes() == b'original'
    print('deployed snapshot')
""")
        (sdk / "run-title.py").write_text("""
from types import SimpleNamespace
import ps5_lock
running = False
def command(settings, cmd, timeout):
    global running
    assert ps5_lock.status()['busy']
    if cmd == 'status':
        return 'ok running app=123 title=TEST00001' if running else 'ok idle'
    if cmd == 'launch TEST00001':
        running = True
        return 'ok launched TEST00001'
    assert cmd == 'kill TEST00001' and running
    return 'ok killed TEST00001'
ps5_console = SimpleNamespace(load_settings=dict, ps5vkctl_command=command)
def run_title(title, *args, **kwargs):
    for op in ('launch ', 'kill '):
        print(ps5_console.ps5vkctl_command({}, op + title))
""")
        cmd = ["bash", tools / "run.sh", "sample", "15"]
        with ps5_lock.session("outside"):
            self.assertEqual(self.invoke(*cmd).returncode, 75)
            self.assertFalse((root / "build").exists())
        r = self.invoke(*CLI, "run", "--owner", "lead", "--eboot", binary, "--", *cmd)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("deployed snapshot", r.stdout)
        self.assertIn("ok killed TEST00001", (root / "build/runs/sample.out").read_text())
        self.assertEqual(binary.read_bytes(), b"next")
        self.assertFalse(ps5_lock.status()["busy"])
        r = self.invoke(*cmd, env={**self.env, ps5_lock._PIN_ENV: "0" * 64})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("changed since reservation", r.stderr)
        self.assertNotIn("deployed", r.stdout)


if __name__ == "__main__":
    unittest.main()
