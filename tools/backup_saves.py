#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""Verified backups for normal saves, profile saves and optional Quick Menu data.

Restoration requires FTP directory rename support and an idle session.
Designed to run before any console test session so guest save data is always
backed up locally outside git under ${MARIACHII_QA_DIR:-~/.local/share/mariachii-qa}/save_backups/.
"""

import argparse
import datetime
import ftplib
import hashlib
import json
import os
import re
import sys
import tempfile
import uuid
from pathlib import Path

if __package__:
    from . import ps5_lock
else:
    import ps5_lock


DEFAULT_HOST = os.environ.get("PS5_HOST", "192.168.50.115")
DEFAULT_PORT = int(os.environ.get("PS5_FTP_PORT", "2121"))
DEFAULT_QA_DIR = Path(os.environ.get("MARIACHII_QA_DIR", str(Path.home() / ".local/share/mariachii-qa")))
DEFAULT_BACKUP_ROOT = DEFAULT_QA_DIR / "save_backups"


ERRORS = ftplib.all_errors + (ValueError, RecursionError, ps5_lock.ConsoleOccupied)
MANIFEST = "manifest.json"


def require_idle(host):
    if __package__:
        from .console_matrix import ConsoleTransport
    else:
        from console_matrix import ConsoleTransport
    ConsoleTransport(host).title_session.require_idle()


def valid_name(name):
    return name not in ("", ".", "..") and not re.search(r"[/\\\x00-\x1f\x7f]", name)


def list_remote_dir(ftp, directory):
    """A missing or unparseable listing is a failure, even after partial results."""
    entries = {}

    def parse(line):
        if not line or re.fullmatch(r"total\s+\d+", line):
            return
        match = re.fullmatch(
            r"([d-])[rwxstST-]{9}\s+\d+\s+\S+\s+\S+\s+(\d+)\s+\S+\s+\S+\s+\S+\s(.+)", line)
        if not match:
            raise ValueError(f"Unrecognized listing in {directory}")
        kind, size, name = match.groups()
        if name in (".", ".."):
            return
        if not valid_name(name) or name in entries:
            raise ValueError(f"Invalid or repeated filename in {directory}")
        entries[name] = None if kind == "d" else int(size)

    ftp.retrlines(f"LIST {directory}", parse)
    return entries


def inventory(ftp, remote, size):
    """None denotes a directory, including empty ones. Keys are relative to remote."""
    entries = {"": size}
    pending = [""] if size is None else []
    while pending:
        folder = pending.pop()
        parent = f"{remote}/{folder}" if folder else remote
        for name, length in list_remote_dir(ftp, parent).items():
            rel = f"{folder}/{name}" if folder else name
            entries[rel] = length
            if length is None:
                pending.append(rel)
    return entries


def require_portable(name, entries):
    # Recovery markers bind a pending operation to specific local inodes.
    # Uploading their contents cannot recreate those identities.
    if name.endswith("save"):
        pattern = r"[0-9a-fA-F]{16}\.(?:creating|replacing|committed|previous|incoming)"
    elif name.endswith("quick"):
        pattern = (r"[0-9a-fA-F]{16}/(?:pending_load|restoring|"
                   r"(?:slot_[0-9]+|undo|resume|pre_load)\.sol\.(?:replacing|committed))")
    else:
        return
    if any(re.fullmatch(pattern, entry) for entry in entries):
        raise ValueError(f"Unfinished local save operation in {name}. Complete recovery before copying.")


def discover(ftp, base, profiles, quick):
    root = list_remote_dir(ftp, base)
    players = {0: ""}
    if "profiles" in root:
        if root["profiles"] is not None:
            raise ValueError("Expected a profiles directory")
        for name, size in list_remote_dir(ftp, base + "/profiles").items():
            if size is None and re.fullmatch(r"[1-9][0-9]*", name):
                players[int(name)] = f"profiles/{name}/"
    result = {}
    for player in sorted(set(profiles) if profiles else players):
        if player not in players:
            raise ValueError(f"Profile {player} does not exist")
        prefix = players[player]
        entries = list_remote_dir(ftp, base + "/" + prefix[:-1]) if prefix else root
        if profiles and "save" not in entries:
            raise ValueError(f"Profile {player} has no save directory")
        for name in ("save", "quick") if quick else ("save",):
            if name in entries:
                if entries[name] is not None:
                    raise ValueError(f"Expected directory {prefix}{name}")
                relative = prefix + name
                result[relative] = inventory(ftp, base + "/" + relative, None)
                require_portable(relative, result[relative])
        if "config.ini" in entries:
            if entries["config.ini"] is None:
                raise ValueError(f"Invalid configuration for profile {player}")
            result[prefix + "config.ini"] = {"": entries["config.ini"]}
    if not any(name.endswith(("save", "quick")) for name in result):
        raise ValueError("No save directories found")
    return result


def retrieve(ftp, remote, size, output=None):
    digest = hashlib.sha256()
    received = 0

    def receive(block):
        nonlocal received
        received += len(block)
        if received > size or (output is not None and output.write(block) != len(block)):
            raise ValueError(f"Transfer size mismatch for {remote}")
        digest.update(block)

    ftp.retrbinary(f"RETR {remote}", receive)
    if received != size:
        raise ValueError(f"Short transfer for {remote}")
    return [size, digest.hexdigest()]


def local_tree(path):
    result = {}
    pending = [path]
    while pending:
        current = pending.pop()
        relative = "" if current == path else current.relative_to(path).as_posix()
        if current.is_symlink() or not valid_name(current.name):
            raise ValueError("Unsafe entry in backup")
        if current.is_dir():
            result[relative] = None
            pending.extend(current.iterdir())
        elif current.is_file():
            with current.open("rb") as stream:
                result[relative] = [current.stat().st_size, hashlib.file_digest(stream, "sha256").hexdigest()]
        else:
            raise ValueError(f"Missing or unsupported backup file {current}")
    return result


def verified_manifest(src):
    if (src / MANIFEST).is_symlink():
        raise ValueError("Linked backup manifest")
    data = json.loads((src / MANIFEST).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("roots"), dict):
        raise ValueError("Missing or incompatible backup manifest")
    roots = data["roots"]
    for name, entries in roots.items():
        if not re.fullmatch(r"(?:profiles/[1-9][0-9]*/)?(?:save|quick|config\.ini)", name):
            raise ValueError("Unexpected backup root")
        root = src / name
        if root.resolve() != root or local_tree(root) != entries or root.is_file() != (root.name == "config.ini"):
            raise ValueError(f"Backup verification failed for {name}")
        require_portable(name, entries)
    return roots


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def verify_contents(ftp, remote, hashes):
    for key, digest in hashes.items():
        path = remote + "/" + key if key else remote
        if digest is not None and retrieve(ftp, path, digest[0]) != digest:
            raise ValueError(f"Contents changed at {path}")


def capture(ftp, base, dest, profiles, quick):
    listing = discover(ftp, base, profiles, quick)
    manifest = {"version": 1, "roots": {}}
    for name, items in listing.items():
        hashes = manifest["roots"][name] = {}
        for key, size in items.items():
            path = dest / name / key
            if size is None:
                path.mkdir(parents=True, exist_ok=True)
                hashes[key] = None
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as output:
                remote = base + "/" + path.relative_to(dest).as_posix()
                hashes[key] = retrieve(ftp, remote, size, output)
                output.flush()
                os.fsync(output.fileno())
    # A second listing alone cannot detect same-size changes during the transfer.
    for name, hashes in manifest["roots"].items():
        verify_contents(ftp, base + "/" + name, hashes)
    if discover(ftp, base, profiles, quick) != listing:
        raise ValueError("The save listing changed during backup")
    with (dest / MANIFEST).open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, sort_keys=True)
        file.flush()
        os.fsync(file.fileno())
    roots = verified_manifest(dest)
    for folder, _, _ in os.walk(dest, topdown=False):
        sync_dir(folder)
    return roots


def stage_restore(ftp, source, remote, items):
    for key in sorted(items):
        path = remote + "/" + key if key else remote
        if items[key] is None:
            ftp.mkd(path)
        else:
            with (source / key).open("rb") as data:
                ftp.storbinary(f"STOR {path}", data)
            if retrieve(ftp, path, items[key][0]) != items[key]:
                raise ValueError(f"Uploaded contents differ for {path}")
    sizes = {key: value and value[0] for key, value in items.items()}
    if inventory(ftp, remote, sizes[""]) != sizes:
        raise ValueError(f"Uploaded listing differs for {remote}")
    return sizes


def reverse_moves(ftp, host, moves):
    """A lost RNTO reply does not tell us whether the server moved the file."""
    if not moves:
        return
    try:
        require_idle(host)
    except ERRORS as exc:
        for source, dest, _, _ in reversed(moves):
            print(f"Recovery required for {dest} -> {source}: {exc}", file=sys.stderr)
        return
    for source, dest, sizes, uploaded in reversed(moves):
        try:
            if getattr(ftp, "sock", True) is None:
                raise ConnectionError("FTP disconnected")
            parent, src = source.rsplit("/", 1)
            dst = dest.rsplit("/", 1)[1]
            listing = list_remote_dir(ftp, parent)
            if src in listing and dst not in listing:
                continue  # The forward rename failed before publication.
            if src in listing or dst not in listing or listing[dst] != sizes[""]:
                raise ValueError("Ambiguous rename result")
            if inventory(ftp, dest, listing[dst]) != sizes:
                raise ValueError("Tree changed after rename")
            if uploaded is not None:
                verify_contents(ftp, dest, uploaded)
            # Never roll a parked original back on top of another live tree.
            if list_remote_dir(ftp, parent) != listing:
                raise ValueError("Directory changed while verifying rollback")
            ftp.rename(dest, source)
        except ERRORS as exc:
            print(f"Recovery required for {dest} -> {source}: {exc}", file=sys.stderr)


def install(ftp, src, base, roots, host):
    if not roots:
        raise ValueError("No selected backup contents")
    suffix = uuid.uuid4().hex
    staged, moves = {}, []
    originals = {}
    for name in roots:
        parent = base
        for part in name.split("/"):
            listing = list_remote_dir(ftp, parent)
            if part not in listing:
                break
            if (listing[part] is None) == (part == "config.ini"):
                raise ValueError(f"Unexpected restore target type: {name}")
            parent += "/" + part
        else:
            originals[name] = inventory(ftp, parent, listing[part])
            require_portable(name, originals[name])
    try:
        for name, entries in roots.items():
            parent = base
            for part in name.split("/")[:-1]:
                if part not in list_remote_dir(ftp, parent):
                    ftp.mkd(parent + "/" + part)
                parent += "/" + part
            live = base + "/" + name
            stage = live + ".restore-" + suffix
            if stage.rsplit("/", 1)[1] in list_remote_dir(ftp, parent):
                raise ValueError(f"Restore staging path already exists: {stage}")
            staged[name] = (stage, stage_restore(ftp, src / name, stage, entries))

        # Publish entire trees so extra files cannot survive inside live saves.
        require_idle(host)
        for name, (stage, sizes) in staged.items():
            live = base + "/" + name
            parent, leaf = live.rsplit("/", 1)
            listing = list_remote_dir(ftp, parent)
            if (leaf in listing) != (name in originals):
                raise ValueError(f"Restore target changed: {live}")
            if leaf in listing:
                old = live + ".previous-" + suffix
                if (old.rsplit("/", 1)[1] in listing or
                        inventory(ftp, live, listing[leaf]) != originals[name]):
                    raise ValueError(f"Restore target changed: {live}")
                moves.append((live, old, originals[name], None))
                ftp.rename(live, old)
                listing = list_remote_dir(ftp, parent)
            if leaf in listing or listing.get(stage.rsplit("/", 1)[1], -1) != sizes[""]:
                raise ValueError(f"Cannot publish restore to {live}")
            moves.append((stage, live, sizes, roots[name]))
            ftp.rename(stage, live)
    except ERRORS:
        reverse_moves(ftp, host, moves)
        print(f"Check retained restore files ending in {suffix} before retrying", file=sys.stderr)
        raise
    for _, old, _, uploaded in moves:
        if uploaded is None:
            print(f"Previous data preserved at {old}")


@ps5_lock.session("back up saves")
def cmd_backup(args: argparse.Namespace) -> int:
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest = Path(args.out) if args.out else DEFAULT_BACKUP_ROOT / stamp
    try:
        require_idle(args.host)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_symlink() or (dest.exists() and any(dest.iterdir())):
            raise ValueError("Backup destination must be new or empty")
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            work = Path(tmp).resolve()
            incoming = work / "incoming"
            incoming.mkdir(mode=0o700)
            with ftplib.FTP() as ftp:
                ftp.connect(args.host, args.port, timeout=15.0)
                ftp.login()
                roots = capture(ftp, args.remote_root.rstrip("/"), incoming,
                                getattr(args, "profile", None), getattr(args, "include_quick", False))
            require_idle(args.host)
            incoming.replace(dest)
            sync_dir(dest.parent)
            if not args.out:
                link = work / "latest"
                link.symlink_to(dest.name)
                link.replace(dest.parent / "latest")
                sync_dir(dest.parent)
        print(f"[backup_saves] Verified {', '.join(roots)} -> {dest}")
        return 0
    except ERRORS as exc:
        print(f"Backup failed: {exc}", file=sys.stderr)
        return 1


@ps5_lock.session("restore saves")
def cmd_restore(args: argparse.Namespace) -> int:
    try:
        src = Path(args.source).resolve(strict=True)
        roots = verified_manifest(src)
        profiles = set(getattr(args, "profile", None) or [])
        selected = {}
        found = set()
        for name, items in roots.items():
            if name.endswith("config.ini") and not args.include_config:
                continue
            if name.endswith("quick") and not getattr(args, "include_quick", False):
                continue
            player = int(name.split("/")[1]) if name.startswith("profiles/") else 0
            if not profiles or player in profiles:
                if name.endswith("save"):
                    found.add(player)
                selected[name] = items
        if profiles - found or not selected:
            raise ValueError("Requested contents missing from backup")
        require_idle(args.host)
        with ftplib.FTP() as ftp:
            ftp.connect(args.host, args.port, timeout=15.0)
            ftp.login()
            install(ftp, src, args.remote_root.rstrip("/"), selected, args.host)
        print(f"[backup_saves] Restored {', '.join(selected)} from {src}")
        return 0
    except ERRORS as exc:
        print(f"Restore failed: {exc}", file=sys.stderr)
        return 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Backup/restore PS5 /data/mariachii/save/ over FTP.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("backup", help="Verify saves from all profiles and config.ini")
    pb.add_argument("--host", default=DEFAULT_HOST)
    pb.add_argument("--port", type=int, default=DEFAULT_PORT)
    pb.add_argument("--remote-root", default="/data/mariachii")
    pb.add_argument("--profile", action="append", type=int, help="Only this profile (repeatable, 0 is primary)")
    pb.add_argument("--include-quick", action="store_true", help="Also include states, photos and preferences")
    pb.add_argument("--out", default="", help="Destination directory (default: save_backups/<timestamp>)")

    pr = sub.add_parser("restore", help="Restore a local backup directory to /data/mariachii/save/")
    pr.add_argument("source", help="Verified backup directory containing manifest.json")
    pr.add_argument("--host", default=DEFAULT_HOST)
    pr.add_argument("--port", type=int, default=DEFAULT_PORT)
    pr.add_argument("--remote-root", default="/data/mariachii")
    pr.add_argument("--profile", action="append", type=int, help="Only this profile (repeatable, 0 is primary)")
    pr.add_argument("--include-quick", action="store_true", help="Restore backed-up Quick Menu directories")
    pr.add_argument("--include-config", action="store_true")

    args = ap.parse_args()
    if args.cmd == "backup":
        return cmd_backup(args)
    return cmd_restore(args)


if __name__ == "__main__":
    raise SystemExit(main())
