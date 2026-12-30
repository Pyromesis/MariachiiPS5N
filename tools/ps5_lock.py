#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Serialize access to one shared PS5 across tools, shells and checkouts on this host."""
import argparse
import contextlib
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import threading
import time


LOCK_PATH = Path("/tmp/mariachii_ps5.lock")
_FD_ENV = "MARIACHII_PS5_LOCK_FD"
_PIN_ENV = "MARIACHII_PS5_EBOOT_SHA256"
_guard = threading.RLock()
_active_fd = None
_users = 0


def _open(*, create):
    flags = os.O_RDWR | os.O_CREAT if create else os.O_RDONLY
    fd = os.open(LOCK_PATH, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_nlink != 1:
        os.close(fd)
        raise SystemExit(f"Unsafe console lock file: {LOCK_PATH}")
    return fd


def _read(fd):
    # Metadata is informational. Only the kernel lock establishes ownership.
    try:
        data = json.loads(os.pread(fd, 4096, 0).split(b"\n", 1)[0])
        if isinstance(data, dict):
            return data
    except ValueError:
        pass
    return {}


def _write(fd, info):
    data = json.dumps(info, ensure_ascii=True).encode() + b"\n"
    if os.pwrite(fd, data, 0) != len(data):
        raise OSError("Short write to PS5 lock metadata")
    os.ftruncate(fd, len(data))


def status():
    """Local only. Ignore leftover metadata after normal exit, SIGKILL or reboot."""
    try:
        fd = _open(create=False)
    except FileNotFoundError:
        return {"busy": False}
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return {**_read(fd), "busy": True}
        return {"busy": False}
    finally:
        os.close(fd)


def _describe(info):
    return (f"owner={info.get('owner', '?')} pid={info.get('pid', '?')} "
            f"purpose={info.get('purpose', '?')} since={info.get('since', '?')} "
            f"eboot={info.get('eboot_sha256', '-')}")


def _label(value):
    return "".join(c if c.isprintable() else " " for c in value)[:96]


def _inherited():
    # A label, inherited environment variable or PID alone never grants access.
    # A real child can re-lock the same open file description without waiting.
    try:
        fd = int(os.environ.get(_FD_ENV, "-1"))
        if fd >= 3 and os.path.samestat(os.fstat(fd), LOCK_PATH.lstat()):
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return os.dup(fd)
    except (ValueError, OverflowError, OSError):
        pass
    return None


def _acquire(purpose, owner, wait):
    inherited = _inherited()
    if inherited is not None:
        return inherited
    fd = _open(create=True)
    try:
        deadline = time.monotonic() + wait
        announced = False
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    print(f"PS5 busy: {_describe(_read(fd))}", file=sys.stderr)
                    raise SystemExit(os.EX_TEMPFAIL)
                if not announced:
                    print(f"Waiting up to {wait:g}s for PS5: {_describe(_read(fd))}",
                          file=sys.stderr, flush=True)
                    announced = True
                time.sleep(min(0.2, remaining))
        _write(fd, {
            "owner": _label(owner or os.getenv("MARIACHII_PS5_OWNER") or "local"),
            "purpose": _label(purpose),
            "pid": os.getpid(),
            "since": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        })
        return fd
    except BaseException:
        os.close(fd)
        raise


@contextlib.contextmanager
def session(purpose, *, owner=None, wait=0):
    """Hold across the complete operation, including nested helpers and cleanup."""
    global _active_fd, _users
    if not math.isfinite(wait) or wait < 0:
        raise ValueError("PS5 wait must be finite and nonnegative")
    with _guard:
        if _active_fd is None:
            _active_fd = _acquire(purpose, owner, wait)
        _users += 1
        fd = _active_fd
    try:
        yield fd
    finally:
        with _guard:
            _users -= 1
            if not _users:
                # LOCK_UN would also release the parent's or a surviving child's lock.
                _active_fd = None
                os.close(fd)


def child_kwargs():
    """Pass the reservation only to subprocesses that participate in this run."""
    if _active_fd is None:
        raise RuntimeError("Console subprocess requires a PS5 session")
    return {"pass_fds": (_active_fd,), "env": {**os.environ, _FD_ENV: str(_active_fd)}}


def fingerprint(eboot):
    h = hashlib.sha256()
    with open(eboot, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def pin_build(fd, digest):
    expected = os.getenv(_PIN_ENV)
    if expected and digest != expected:
        raise SystemExit("Staged eboot changed since reservation. Recheck the build before deploying.")
    _write(fd, {**_read(fd), "eboot_sha256": digest})


class ConsoleOccupied(RuntimeError):
    """A running or unidentified app is never an automatic restart target."""


class TitleSession:
    """Check the console separately from the host lock. Only close the app we launched."""

    def __init__(self, title, control):
        self.title = title
        self.control = control
        self.instance = None

    def _status(self):
        try:
            return self.control("status", timeout=10).strip()
        except OSError as exc:
            raise ConsoleOccupied("Cannot confirm console status. Leaving it alone.") from exc

    def require_idle(self):
        if self._status() != "ok idle":
            raise ConsoleOccupied("PS5 is active or idle state is unknown. Leaving it alone.")

    def launch(self, custom=None):
        self.instance = None
        self.require_idle()
        if custom is None:
            reply = self.control(f"launch {self.title}", timeout=120)
            if reply.split()[:3] != ["ok", "launched", self.title]:
                raise ConsoleOccupied(f"Launch was not confirmed: {reply}")
        else:
            reply = custom()
        current = self._status()
        if not re.fullmatch(r"ok running app=\d+ title=" + re.escape(self.title), current):
            raise ConsoleOccupied("Could not confirm the launched app. Leaving it alone.")
        self.instance = current
        return reply

    def owns_current(self):
        current = self._status()
        if current == "ok idle":
            self.instance = None
            return False
        if not self.instance or current != self.instance:
            self.instance = None
            raise ConsoleOccupied("Application changed. Refusing to close it.")
        return True

    def close(self):
        if not self.owns_current():
            return "ok idle"
        reply = self.control(f"kill {self.title}", timeout=60)
        if not reply.startswith(("ok killed ", "ok idle ")):
            raise ConsoleOccupied(f"Shutdown was not confirmed: {reply}")
        self.instance = None
        return reply


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    show = sub.add_parser("status", help="inspect the local reservation without contacting the PS5")
    show.add_argument("--json", action="store_true")
    run = sub.add_parser("run", help="reserve the PS5 for a command or a whole shell session")
    run.add_argument("--owner", help="short operator label (default MARIACHII_PS5_OWNER)")
    run.add_argument("--purpose", default="session", help="short non-sensitive task label")
    run.add_argument("--wait", type=float, default=0, help="seconds to wait, default fail fast (exit 75)")
    run.add_argument("--eboot", type=Path, help="pin this executable before waiting for tools/run.sh")
    run.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.action == "status":
        info = status()
        if args.json:
            print(json.dumps(info))
        else:
            print("PS5 reserved: " + _describe(info) if info["busy"] else
                  "PS5 unreserved locally. Console activity has not been checked.")
        return 0
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not cmd or not math.isfinite(args.wait) or args.wait < 0:
        run.error("supply a finite nonnegative wait and a command after --")
    digest = fingerprint(args.eboot) if args.eboot else None
    with session(args.purpose, owner=args.owner, wait=args.wait) as fd:
        if digest:
            if fingerprint(args.eboot) != digest:
                raise SystemExit("The executable changed while waiting. Recheck the build.")
            pin_build(fd, digest)
            os.environ[_PIN_ENV] = digest
        os.environ[_FD_ENV] = str(fd)
        os.set_inheritable(fd, True)
        # No supervisor to outlive its command. Preserve signals, terminal and exit status.
        os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except OSError as exc:
        sys.exit(f"PS5 reservation failed: {exc}")
