#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
# SPDX-License-Identifier: GPL-3.0-only
"""End-to-end tests for Mariachii Tester Hub (split server, triage worker, AI queue, WebUI)."""

from __future__ import annotations

import asyncio
import base64
from contextlib import closing, contextmanager, redirect_stdout
from compression import zstd
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import aiohttp
from PIL import Image

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from ai_queue import UNTRUSTED_BEGIN, UNTRUSTED_END, format_ticket_markdown, build_ticket_bundle, main as ai_queue_main  # noqa: E402
from server import DualHubServer, HubConfig, is_git_rev_allowed  # noqa: E402
from triage_worker import build_gpu1_env, compute_pixel_diff, process_available_jobs, run_processed_reverify  # noqa: E402


def compute_pixel_diff_check(a_bytes: bytes, b_bytes: bytes, tmp_dir: Path) -> dict:
    pa = tmp_dir / "a_cmp.png"
    pb = tmp_dir / "b_cmp.png"
    pd = tmp_dir / "d_cmp.png"
    pa.write_bytes(a_bytes)
    pb.write_bytes(b_bytes)
    return compute_pixel_diff(pa, pb, pd)


def make_png_bytes(color: tuple[int, int, int], size: tuple[int, int] = (32, 18)) -> bytes:
    im = Image.new("RGB", size, color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def make_minimal_mcrash_bytes(git_rev: str = "rev1234", fault_kind_id: int = 1) -> bytes:
    # Matches tools/mcrash_triage.py HDR_STRUCT: <8sIIIIQQQIIIIIIIIQQQIIQQ24s24s (0xB0 bytes)
    hdr_struct = struct.Struct("<8sIIIIQQQIIIIIIIIQQQIIQQ24s24s")
    return hdr_struct.pack(
        b"MCRSH001",
        1,              # version
        hdr_struct.size,
        0,              # section_count
        1,              # flags (is_jit)
        0x0100123400000000,  # program_id
        123456789,      # timestamp_ns
        42,             # present_count
        2048,           # dm_free_mib
        1024,           # dm_largest_mib
        2048,           # sim_dm_ballast_mib
        145,            # sim_gpu_scale_pct
        fault_kind_id,  # SigSegv
        11,             # signal_num
        2,              # core_id
        0x99,           # thread_handle
        0xDEAD0000,     # fault_gva
        0x401234,       # host_rip
        0,              # esr_or_reason
        0,              # svc_break_res
        0,              # pad
        0,              # svc_break_info1
        0,              # svc_break_info2
        git_rev.encode("utf-8")[:23],
        b"PS5-tester",
    )


def zstd_compress(raw: bytes) -> bytes:
    comp = zstd.ZstdCompressor(level=1)
    return comp.compress(raw) + comp.flush()



def rendered_summary(runs: int) -> str:
    return f"replay: rendered -> replay.png (32x18) | total=6.0 ms (runs={runs}, gpu=1.0 ms, passes=1, draws=1)"


def sequence_summary(total: int) -> str:
    return f"replay: mseq_flicker frames={total} luma_range=0.1 even_odd=0.1 tMAE=0.1 alt_px=0"


def replay_slot(index: int, total: int, source: int | str | None = None) -> list[str]:
    slot = f"{index + 1}/{total} f{100 + index if source is None else source}"
    return [
        f"replay: mseq start frame {slot} passes=1 draws=1 comps=0 copies=0",
        f"replay: mseq frame {slot} passes=1 draws=1 gpu=1.00 ms -> replay_f{index:02d}.png",
    ]



class TesterHubE2EBase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="mariachii_hub_test_")
        self.root = Path(self._tmp.name)
        self.data_dir = self.root / "data"
        self.qa_dir = self.root / "qa"
        self.admin_token = "adm_secret_test_token_123456"
        self.cfg = HubConfig(
            data_dir=self.data_dir,
            qa_dir=self.qa_dir,
            ingest_host="127.0.0.1",
            ingest_port=0,
            admin_host="127.0.0.1",
            admin_port=0,
            admin_token=self.admin_token,
            max_gb=50.0,
            rate_limit_rpm=500,
            min_git_rev="",
            public_ingest_url="https://ingest.example.invalid",
        )
        self.srv = DualHubServer(self.cfg)
        await self.srv.start()
        self.ingest_url = f"http://127.0.0.1:{self.srv.ingest_port}"
        self.admin_url = f"http://127.0.0.1:{self.srv.admin_port}"
        self.client = aiohttp.ClientSession(cookie_jar=aiohttp.CookieJar(unsafe=True))

    async def asyncTearDown(self) -> None:
        await self.client.close()
        await self.srv.stop()
        self._tmp.cleanup()

    async def _admin_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.admin_token}"}

    async def _mint_tester(self, name: str, *, bind: bool = True, hardware_id: str | None = None) -> dict:
        async with self.client.post(
            f"{self.admin_url}/admin/api/testers",
            headers=await self._admin_headers(),
            json={"name": name},
        ) as r:
            self.assertEqual(r.status, 200)
            data = await r.json()
            tester = data["tester"]
            if bind:
                hwid = hardware_id or hashlib.sha256(f"test-hwid:{tester['id']}".encode("utf-8")).hexdigest()
                ok, _ = self.srv.db.bind_tester_hardware(tester["id"], hwid)
                self.assertTrue(ok)
                tester["hardware_id"] = hwid
            else:
                tester["hardware_id"] = hardware_id or ""
            return tester

    @staticmethod
    def _tester_headers(tester: dict, **extra: str) -> dict[str, str]:
        hdrs = {"Authorization": f"Bearer {tester['tester_key']}"}
        if tester.get("hardware_id"):
            hdrs["X-Mariachii-Hardware-Id"] = tester["hardware_id"]
        hdrs.update(extra)
        return hdrs
