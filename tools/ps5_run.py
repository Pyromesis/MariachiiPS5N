#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Deploy a stable title snapshot and keep the PS5 reservation through teardown."""
import contextlib
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import ps5_lock


def inventory(folder):
    files = {}
    for path in folder.rglob("*"):
        if path.is_file():
            st = path.stat()
            files[path.relative_to(folder)] = st.st_ino, st.st_size, st.st_mtime_ns
    return files


def snapshot(fd, source, destination):
    # Builds in the shared checkout may continue while the PS5 is reserved.
    before = inventory(source)
    digest = ps5_lock.fingerprint(source / "eboot.bin")
    ps5_lock.pin_build(fd, digest)
    shutil.copytree(source, destination)
    if inventory(source) != before or ps5_lock.fingerprint(destination / "eboot.bin") != digest:
        raise SystemExit("Title changed during staging. Recheck the build before deploying.")
    if ((destination / "sce_sys/param.json").read_bytes() !=
            Path("platform/ps5/sce_sys/param.json").read_bytes()):
        raise SystemExit("Staged title metadata differs from the project.")
    print(f"PS5 candidate SHA-256 {digest}", flush=True)


def run(fd, tools, title, seconds, logs, name, elf):
    sys.path.insert(0, str(tools))
    spec = importlib.util.spec_from_file_location("run_title", tools / "run-title.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    api = runner.ps5_console
    settings = api.load_settings()

    def control(command, timeout):
        return api.ps5vkctl_command(settings, command, timeout=timeout)

    app = ps5_lock.TitleSession(title, control)

    def guarded_command(settings, command, timeout=60):
        if command == f"launch {title}":
            return app.launch()
        if command == f"kill {title}":
            return app.close()
        return control(command, timeout)

    # Adapt only this runner instance. Keep the shared console SDK unchanged.
    runner.ps5_console = SimpleNamespace(load_settings=lambda: settings,
                                         ps5vkctl_command=guarded_command)
    with tempfile.TemporaryDirectory(prefix="mariachii-deploy-") as temp:
        folder = Path(temp) / title
        snapshot(fd, Path("dist") / title, folder)
        app.require_idle()
        deploy = subprocess.run(
            [sys.executable, "-B", tools / "deploy-title-folder.py",
             "--always", "eboot.bin", "--always", "sce_sys/param.json", folder],
            stdout=subprocess.PIPE, text=True, **ps5_lock.child_kwargs())
        print("\n".join(deploy.stdout.splitlines()[-3:]))
        if deploy.returncode:
            raise SystemExit(deploy.returncode)

    logs.mkdir(parents=True, exist_ok=True)
    output = logs / f"{name}.out"
    with output.open("w+") as stream:
        try:
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                runner.run_title(
                    title, r"\[Mariachii\] (exit status|PHASE[0-9]+ COMPLETE)|CRASH|Unhandled",
                    seconds, str(logs / f"{name}.log"), (),
                    r"\[Mariachii\]|CRITICAL|PASS|FAIL|crash|fault", elf, exit_grace=15.0,
                )
        finally:
            stream.seek(0)
            shutil.copyfileobj(stream, sys.stdout)


if __name__ == "__main__":
    try:
        with ps5_lock.session("deploy and run") as fd:
            run(fd, Path(sys.argv[1]), sys.argv[2], float(sys.argv[3]),
                Path(sys.argv[4]), sys.argv[5], sys.argv[6])
    except (OSError, ps5_lock.ConsoleOccupied) as exc:
        sys.exit(f"PS5 run stopped: {exc}")
