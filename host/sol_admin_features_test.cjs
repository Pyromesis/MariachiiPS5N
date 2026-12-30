// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
// Only sol_admin_features_test.py supplies a disposable origin and report IDs.
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");

const fixture = JSON.parse(fs.readFileSync(0, "utf8"));
assert.equal(process.argv.length, 2);
assert.match(path.basename(process.cwd()), /^admin-check-/);
assert(Number.isInteger(fixture.port) && fixture.port > 0 && fixture.port <= 65535);
for (const id of [fixture.target, fixture.before, fixture.pending]) assert.match(id, /^[0-9a-f-]{36}$/);
const origin = "http://127.0.0.1:" + fixture.port;
const reportPath = path.resolve("data/reports", fixture.target);
const crashPath = path.resolve("data/crashes", fixture.pending + ".mcrash");
const reportAPI = "/admin/api/reports/" + fixture.target;
const screenshot = path.join(reportPath, "screenshot.png");
const original = fs.readFileSync(screenshot);
const retained = path.resolve("data/reports", fixture.before, "screenshot.png");
const earlier = fs.readFileSync(retained);
const crash = fs.readFileSync(crashPath);

async function processedTab(page) {
    assert.equal(await page.locator("#badge-processed-count").textContent(), "1");
    await page.locator('[data-tab="processed"]').click();
    const card = page.locator("#processed-list .feed-card").filter({hasText: fixture.processed_ticket});
    await card.waitFor();
    await card.click();
    await page.locator("#processed-content").waitFor();
    assert(await page.locator("#btn-proc-promote").isDisabled());
    await page.locator("#btn-proc-archive").click();
    await page.locator("#archive-processed-dialog").waitFor();
    await page.locator("#archive-note-input").fill("No replay fixture");
    await page.locator("#archive-confirm").click();
    await page.locator("#archive-processed-dialog").waitFor({state: "hidden"});
    await page.waitForFunction(() => document.getElementById("badge-processed-count").textContent === "0");
    await page.locator("#processed-filter").selectOption("archived");
    await card.waitFor();
    await page.locator('[data-tab="feed"]').click();
}

async function statistics(page, legacy) {
    await page.locator('[data-tab="statistics"]').click();
    const rows = page.locator("#stats-body tr");
    await rows.nth(2).waitFor();
    const values = await page.locator("#stats-hours, #stats-reports, #stats-rate, #stats-crashes").allTextContents();
    assert.deepEqual(values, legacy ? ["—", "2", "—", "1"] : ["2h 00m", "2", "0.5", "1"]);
    const amber = rows.filter({hasText:"Amber"});
    const cells = await amber.locator("td").allTextContents();
    assert.equal(cells[5], "1");
    assert.equal(cells[6], "0");
    if (legacy) {
        assert.match(await page.locator("#stats-status").textContent(), /Playtime needs/);
        assert.equal(cells[1], "Untracked");
        assert.equal(cells[2], "2");
        assert.equal(cells[3], "—");
    } else {
        assert.match(cells[1], /^1h 30mSince /);
        assert.equal(cells[2], "21 since tracking");
        assert.deepEqual(cells.slice(3, 5), ["0.67", "1h 30m"]);
        await page.locator("#stats-sort").selectOption("lowest");
        assert.match(await rows.first().innerText(), /Blue/);
        await page.locator("#stats-filter").selectOption("none");
        assert.equal(await rows.count(), 1);
        assert.match(await rows.innerText(), /No reports yet/);
        await page.locator("#stats-filter").selectOption("revoked");
        assert.equal(await rows.count(), 1);
        assert.match(await rows.innerText(), /Revoked/);
        await page.locator("#stats-filter").selectOption({index:0});
        await page.locator("#stats-search").fill("amber");
        assert.equal(await rows.count(), 1);
        assert.equal(await page.locator("#stats-rate").textContent(), "0.67");
        await page.locator("#stats-search").fill("");
    }
    await page.locator('[data-tab="feed"]').click();
}

async function playback(page, reconcile) {
    const play = page.locator("#audio-play"), seek = page.locator("#audio-seek");
    await play.waitFor();
    assert.equal(await seek.getAttribute("max"), "96001");
    assert.equal(await seek.inputValue(), "0");
    assert.equal(await page.locator("#audio-time").textContent(), "0.00 / 2.00 s");
    assert.deepEqual(await page.evaluate(() => window.starts), []);
    await play.click();
    await page.waitForFunction(() => document.querySelector("#audio-seek").valueAsNumber > 0);
    await play.click();
    assert.equal(await play.textContent(), "Play audio");
    await seek.evaluate(input => {
        input.value = "48000";
        input.dispatchEvent(new Event("input"));
    });
    assert.equal(await page.locator("#audio-time").textContent(), "1.00 / 2.00 s");
    if (reconcile) {
        await reconcile();
        assert.equal(await seek.inputValue(), "48000");
        assert.equal(await play.textContent(), "Play audio");
    }
    await play.click();
    await page.waitForFunction(() => document.querySelector("#audio-seek").valueAsNumber > 48000);
    const expected = [48000, 96001, -0.5, 0.25, 0.125, -0.0625, -0.03125, 0.015625];
    assert.deepEqual(await page.evaluate(() => window.starts), [[...expected, 0], [...expected, 1]]);
    for (const name of ["logs", "profiler"]) {
        await page.locator('[data-detail="' + name + '"]').click();
        assert(!(await page.locator("#detail-output").textContent()).includes("A".repeat(96)));
    }
}

async function inspect(browser, legacy) {
    const page = await browser.newPage({viewport:{width:1600, height:1000}, locale:"en-US", serviceWorkers:"block"});
    page.setDefaultTimeout(10000);
    const errors = [];
    let armed = false, deletes = 0, previews = 0, queries = 0;
    // Only the inbox snapshot is delayed. Detail, PCM and all on-disk
    // records remain those committed by the disposable receiver.
    let hideNext = legacy ? null : fixture.target, delayed = 0, recordings = 0;
    if (!legacy) await page.clock.install();
    page.on("pageerror", e => errors.push(e.message));
    page.on("response", response => {
        const p = new URL(response.url()).pathname;
        if (response.status() >= 400 && p !== "/favicon.ico") errors.push([p, response.status()]);
    });
    await page.route("**/*", async route => {
        const req = route.request(), url = new URL(req.url()), p = url.pathname;
        if (url.origin !== origin) {
            errors.push("unexpected origin");
            return route.abort();
        }
        if (req.method() === "DELETE") {
            if (legacy || !armed || p !== reportAPI || req.postDataJSON().confirm_id !== fixture.target) {
                errors.push("unexpected deletion");
                return route.abort();
            }
            armed = false;
            ++deletes;
        }
        if (p.endsWith("/delete-preview")) ++previews;
        if (p === "/admin/api/statistics") ++queries;
        if (p === reportAPI && req.method() === "GET") ++recordings;
        if (p === "/admin/api/feed" && hideNext) {
            const id = hideNext;
            hideNext = null;
            const response = await route.fetch({maxRedirects:0});
            const body = await response.json();
            assert(body.reports.some(report => report.id === id));
            body.reports = body.reports.filter(report => report.id !== id);
            ++delayed;
            return route.fulfill({response, json:body});
        }
        // Exercise the old response shape without changing the server, media or counts.
        if (legacy && (p === "/admin/api/testers" || /^\/admin\/api\/(reports|crashes)\/[\da-f-]+$/.test(p))) {
            const response = await route.fetch({maxRedirects:0});
            const body = await response.json();
            delete body.statistics_available;
            const item = body.report || body.crash;
            if (item) {
                for (const key of ["storage_path", "triage_path", "metadata_only", "frames", "evidence"])
                    delete item[key];
            }
            return route.fulfill({response, json:body});
        }
        return route.continue();
    });
    // Observe actual Web Audio starts without substituting the buffer or playback clock.
    await page.addInitScript(() => {
        window.starts = [];
        const start = AudioBufferSourceNode.prototype.start;
        AudioBufferSourceNode.prototype.start = function (...args) {
            const b = this.buffer;
            const samples = [0, 48000, 96000].flatMap(i => [b.getChannelData(0)[i], b.getChannelData(1)[i]]);
            window.starts.push([b.sampleRate, b.length, ...samples, args[1]]);
            return start.apply(this, args);
        };
    });
    await page.goto(legacy ? origin : origin + "/#report=" + fixture.target);
    await page.locator("#auth-token-input").fill(fixture.token);
    await page.locator("#auth-form button[type=submit]").click();
    await page.locator("#ws-pill.live").waitFor();
    const cards = page.locator("#feed-list .feed-card");
    const select = async title => {
        await cards.filter({hasText:title}).click();
        await page.locator("#insp-title").filter({hasText:title}).waitFor();
    };
    const reconcile = async () => {
        assert(await page.locator("#ws-pill.live").isVisible());
        const next = page.waitForResponse(r => new URL(r.url()).pathname === "/admin/api/feed");
        await page.clock.runFor(41000);
        await (await next).finished();
    };
    if (!legacy) {
        // The first snapshot predates this receipt. The socket hello must
        // recover the private link without a manual selection or a reload.
        await page.locator("#audio-play").waitFor();
        assert.equal(delayed, 1);
        assert.equal(await page.locator("#insp-title").textContent(), "Stereo interval");
        assert.equal(await page.locator("#audio-seek").inputValue(), "0");
        assert.equal(await cards.count(), 1);
        assert.equal(await cards.locator(".cat-audio.has-recording").textContent(), "Audio · 2.00 s");
        await page.locator("#clear-filters").click();
        await cards.filter({hasText:"Earlier counters"}).waitFor();
        const category = page.locator("#filter-category");
        await category.selectOption("audio");
        await cards.filter({hasText:"Queued analysis"}).waitFor({state:"detached"});
        assert.equal(await cards.count(), 2);
        assert.equal(await cards.filter({hasText:"Earlier counters"}).locator(".cat-audio").textContent(), "Audio · No clip");
        for (const kind of ["input", "softlock"]) {
            const response = page.waitForResponse(r => new URL(r.url()).searchParams.get("category") === kind);
            await category.selectOption(kind);
            assert.ok((await response).ok());
            await page.locator("#feed-list .list-empty").waitFor();
            assert.equal(await cards.count(), 0);
        }
        // Same-tab navigation supersedes the Softlock filter and the previous
        // inspector. No socket event follows the next stale snapshot.
        await page.evaluate(id => { location.hash = "report=" + id; }, fixture.before);
        await page.locator("#insp-title").filter({hasText:"Earlier counters"}).waitFor();
        assert(await page.locator("#audio-play").isHidden());
        assert.equal(await category.inputValue(), "");
        hideNext = fixture.target;
        await page.evaluate(id => { location.hash = "report=" + id; }, fixture.target);
        await page.locator("#feed-list .list-empty").waitFor();
        assert(await page.locator("#inspector-content").isHidden());
        assert.equal(delayed, 2);
        await page.clock.runFor(11000);
        await page.locator("#audio-play").waitFor();
        assert.equal(await page.locator("#insp-title").textContent(), "Stereo interval");

        // Also recover a missed delivery with no pending link, without
        // taking the user's selection away or autoplaying the new recording.
        hideNext = fixture.target;
        await page.locator("#clear-filters").click();
        await cards.filter({hasText:"Queued analysis"}).waitFor();
        assert.equal(delayed, 3);
        assert.equal(await cards.filter({hasText:"Stereo interval"}).count(), 0);
        await select("Earlier counters");
        await reconcile();
        await cards.filter({hasText:"Stereo interval"}).waitFor();
        assert.equal(await page.locator("#insp-title").textContent(), "Earlier counters");
        assert(await page.locator("#audio-play").isHidden());
        assert.deepEqual(await page.evaluate(() => window.starts), []);
        console.log("PASS delayed private links, same-tab navigation and missed notifications");
    }
    await statistics(page, legacy);
    await select("Earlier counters");
    assert.match(await page.locator("#audio-label").innerText(), /No audio clip/);
    assert(await page.locator("#audio-play").isHidden());
    await select("Queued analysis");
    assert.equal(await page.locator("#disk-path").textContent(),
        legacy ? "crashes/" + fixture.pending + ".mcrash" : crashPath);
    const review = page.locator("#disk-delete"), close = page.locator("#remove-cancel");
    const confirm = page.locator("#remove-confirm"), dialog = page.locator("#remove-dialog");
    if (!legacy) {
        await review.click();
        await page.locator("#remove-message").filter({hasText:"Analysis queued or running"}).waitFor();
        assert(await confirm.isDisabled() && await confirm.isHidden());
        await close.click();
        await dialog.waitFor({state:"hidden"});
    }
    await select("Stereo interval");
    assert.match(await page.locator("#audio-label").innerText(), /Frames 910–969/);
    assert.match(await page.locator("#insp-badges").innerText(),
        /Selected inputs · 60 frames · D-pad right · Left stick up · Right stick down-left · A · ZL/);
    assert.equal(await page.locator("#disk-label").textContent(), legacy ? "Hub folder" : "On disk");
    assert.equal(await page.locator("#disk-path").textContent(), legacy ? "reports/" + fixture.target : reportPath);
    assert.match(await page.locator("#insp-badges").innerText(), /Paused frame/);
    await playback(page, legacy ? null : async () => {
        const before = recordings;
        await reconcile();
        assert.equal(recordings, before);
    });
    await review.click();
    await dialog.waitFor();
    assert.equal(await page.locator("#audio-play").textContent(), "Play audio");
    if (legacy) {
        assert.match(await page.locator("#remove-message").innerText(), /needs an update/);
        assert(await confirm.isDisabled() && await confirm.isHidden());
        await close.click();
        assert.equal(previews + queries + deletes, 0);
        assert.deepEqual(fs.readFileSync(screenshot), original);
        console.log("PASS legacy response fallback, relative paths, no unsupported requests");
    } else {
        await confirm.waitFor();
        assert(await close.evaluate(btn => btn === document.activeElement));
        assert.match(await page.locator("#remove-message").innerText(), /1 file /);
        assert((await page.locator("#remove-path").innerText()).includes(reportPath));
        await close.click();
        await dialog.waitFor({state:"hidden"});
        assert.equal(deletes, 0);
        assert.deepEqual(fs.readFileSync(screenshot), original);
        await review.click();
        await confirm.waitFor();
        const response = page.waitForResponse(r => r.request().method() === "DELETE");
        armed = true;
        await confirm.click();
        const result = await (await response).json();
        assert(result.deleted && result.id === fixture.target && !result.cleanup_pending);
        await dialog.waitFor({state:"hidden"});
        await cards.filter({hasText:"Stereo interval"}).waitFor({state:"detached"});
        assert.equal(deletes, 1);
        assert.equal(previews, 3);
        assert(!fs.existsSync(reportPath));
        await page.reload();
        await page.locator("#ws-pill.live").waitFor();
        await cards.nth(1).waitFor();
        assert.equal(await cards.count(), 2);
        await statistics(page, false);
        assert(queries >= 2);
        await processedTab(page);
        console.log("PASS absolute paths, active blocker, cancel, confirmed removal, processed tab and durable statistics");
    }
    assert.deepEqual(fs.readFileSync(retained), earlier);
    assert.deepEqual(fs.readFileSync(crashPath), crash);
    assert.deepEqual(errors, []);
    await page.close();
}

(async () => {
    const browser = await chromium.launch({headless:true, executablePath:process.env.CHROMIUM_BIN});
    try {
        await inspect(browser, true);
        await inspect(browser, false);
        console.log("PASS stereo PCM playback, pause, seek, redaction and no autoplay");
    } finally {
        await browser.close();
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
