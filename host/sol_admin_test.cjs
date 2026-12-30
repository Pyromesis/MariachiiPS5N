// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only
// Run via sol_reports_test.py against its disposable loopback dashboard only.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const readline = require("node:readline");
const { chromium } = require("playwright");

async function inspect(page, input, port, mode, delta, firstId, pausedOnly) {
    const errors = [];
    page.on("pageerror", e => errors.push(e.message));
    page.on("response", r => {
        if (r.status() >= 400 && !r.url().endsWith("/favicon.ico")) {
            errors.push([r.status(), new URL(r.url()).pathname]);
        }
    });
    page.setDefaultTimeout(12000);
    await page.goto("http://127.0.0.1:" + port + "/");
    await page.locator("#auth-token-input").fill((await input.next()).value);
    await page.locator("#auth-form button[type=submit]").click();
    await page.locator("#ws-pill.live").waitFor();
    const cards = page.locator("#feed-list .feed-card");
    const select = async (label) => {
        await cards.filter({ hasText: label }).click();
        await page.locator("#insp-title").filter({hasText: label}).waitFor();
    };
    const sweep = delta ? [0,1,2,3,4,5,4,3,2,1,0] : [0,1,2,3,4,5];
    const checkPaused = async () => {
        const badges = await page.locator("#insp-badges").innerText();
        assert.match(badges, /Paused frame/);
        assert.doesNotMatch(badges, /partial|replayed|compared/i);
        assert.equal(await page.locator("#seq-scrubber").getAttribute("max"), "0");
        assert.ok(await page.locator("#seq-scrubber").isHidden());
        assert.ok(await page.locator("#seq-play-btn").isHidden());
        assert.equal(await page.locator("#seq-frame-label").textContent(), "Paused screenshot");
        const image = page.locator("#side-img-ps5");
        assert.ok(await image.isVisible());
        assert.equal(await image.getAttribute("alt"), "Paused screenshot");
        assert.match(await image.getAttribute("src"), /screenshot\.png$/);
        await page.waitForFunction(() => {
            const img = document.getElementById("side-img-ps5");
            return img.complete && img.currentSrc === img.src && img.naturalWidth === 1920 && img.naturalHeight === 1080;
        });
        assert.equal(await page.locator("#side-img-replay").getAttribute("src"), null);
        assert.equal(await page.locator("#diff-img").getAttribute("src"), null);
        assert.doesNotMatch(await page.locator("#metrics-strip").innerText(), /\bMAE:/);
    };
    const choose = async index => {
        const slider = page.locator("#seq-scrubber");
        const back = Number(await slider.inputValue()) > index;
        await slider.press(index ? (back ? "ArrowLeft" : "ArrowRight") : "Home");
        const label = (index + 1) + " / 6 · Frame " + (index + firstId);
        await page.waitForFunction(text => document.getElementById("seq-frame-label").textContent.startsWith(text), label);
        assert.equal(await slider.inputValue(), String(index));
    };

    async function inspectFrame(i, pending = false) {
        const images = pending ? ["side-img-ps5"] : ["side-img-ps5", "side-img-replay", "diff-img"];
        await page.waitForFunction(ids => ids.every(id => {
            const img = document.getElementById(id);
            return img.complete && img.naturalWidth === 1920 && img.naturalHeight === 1080 &&
                   img.currentSrc === img.src;
        }), images);
        const paired = await page.evaluate(({images, delta}) => {
            const ctx = document.createElement("canvas").getContext("2d", {willReadFrequently: true});
            return images.map(id => {
                const image = document.getElementById(id);
                const pixel = (x, y) => {
                    ctx.clearRect(0, 0, 1, 1);
                    ctx.drawImage(image, x, y, 1, 1, 0, 0, 1, 1);
                    return [...ctx.getImageData(0,0,1,1).data].slice(0,3);
                };
                const patches = delta ? Array.from({length: 6}, (_, j) =>
                    pixel(208 + 288*j, 256 + 544*(j%2))) : [];
                return {rgb: pixel(960, 540), patches, src: new URL(image.src).pathname};
            });
        }, {images, delta});
        const original = [i%2 ? 224 : 32, 17 + 31*i, i%2 ? 224 : 32];
        const black = [0,0,0];
        assert.deepEqual(paired[0].rgb, original);
        assert.match(paired[0].src, i === 0 ? /screenshot\.png$/ : new RegExp("burst_" + (i-1) + "\\.png$"));
        if (!pending) {
            assert.deepEqual(paired[1].rgb, original);
            assert.deepEqual(paired[2].rgb, black);
            assert.ok(paired[1].src.endsWith("replay_f0" + i + ".png"));
            const mae = delta ? [0.026667,0.037531,0.048395,0.059259,0.070123,0.080988][i] : 0;
            const pills = await page.locator("#metrics-strip .metric-pill").allTextContents();
            assert.ok(pills.includes("MAE: " + mae), "wrong selected MAE for frame " + (i+1));
        }
        if (delta) {
            const native = [[48,20,40],[200,44,214],[64,84,44],[184,104,210],[80,148,48],[168,164,206]];
            const heat = [[128,0,0],[192,22,0],[255,86,0],[255,150,0],[255,214,66],[255,255,162]];
            for (let j = 0; j < 6; ++j) {
                assert.deepEqual(paired[0].patches[j], i === j ? native[i] : original);
                if (!pending) {
                    assert.deepEqual(paired[1].patches[j], original);
                    assert.deepEqual(paired[2].patches[j], i === j ? heat[i] : black);
                }
            }
        }
        return paired[2]?.src;
    }
    if (mode === "live") assert.equal(await cards.count(), 0);
    console.log("ready");
    if (mode === "live") {
        // Keep this same tab connected during all client and lock waits.
        // The DOM timeout starts once even the last report has a receipt.
        assert.equal((await input.next()).value, "submitted");
        await cards.nth(7).waitFor();
        await select("Sol R02 fixture");
        if (pausedOnly) {
            await checkPaused();
        } else {
            assert.equal(await page.locator("#seq-scrubber").getAttribute("max"), "5");
            for (const i of sweep) {
                await choose(i);
                if (delta) await inspectFrame(i, true);
            }
        }
        assert.equal(await page.locator("#side-img-replay").getAttribute("src"), null);
        await page.screenshot({path: "before-triage.png"});
        console.log("pending");
    }
    assert.equal((await input.next()).value, "inspect");
    const receipts = JSON.parse(readFileSync("local-receipts.json", "utf8"));
    await cards.nth(7).waitFor();
    assert.equal(await cards.count(), 8);
    if (mode === "gap") {
        await select("Sol R02 fixture");
        await page.locator('[data-view="side"]').click();
        for (const i of sweep) {
            await choose(i);
            const native = await page.locator("#side-img-ps5").getAttribute("src");
            const replay = await page.locator("#side-img-replay").getAttribute("src");
            const diff = await page.locator("#diff-img").getAttribute("src");
            assert.ok(replay.endsWith("replay_f0" + i + ".png"));
            if (i === 2) {
                assert.match(await page.locator("#seq-frame-label").textContent(), /Missing native/);
                assert.equal(native, null);
                assert.equal(diff, null);
                assert.doesNotMatch(await page.locator("#metrics-strip").innerText(), /\bMAE:/);
                await page.screenshot({path:"missing-third.png"});
            } else {
                assert.ok(native.endsWith(i ? "burst_" + (i-1) + ".png" : "screenshot.png"));
                assert.ok(diff, "later frame missing its own heatmap");
                if (delta) await inspectFrame(i);
            }
        }
        assert.deepEqual(errors, []);
        console.log("PASS explicit third-frame gap, no stale difference or shifted frames");
        return;
    }
    await checkCards(mode);
    if (mode === "fresh" && delta) await legacyInspector();
    if (mode === "fresh") await audioInspector();
    if (mode === "fresh") await checkLayout();
    if (mode === "live") {
        await page.reload();
        await page.locator("#ws-pill.live").waitFor();
        await cards.nth(7).waitFor();
        await checkCards("reload");
    }

    async function checkLayout() {
        await select("Sol R02 fixture");
        if (pausedOnly) await checkPaused();
        else await page.locator('[data-view="wipe"]').click();
        const actions = ["btn-vet-dismiss", "btn-vet-merge", "merge-target-input",
                         "btn-vet-golden", "btn-vet-ai", "vet-hint-input"];
        assert.deepEqual(await page.locator(".vet-bar button, .vet-bar input").evaluateAll(
            items => items.map(el => el.id)), actions);
        const sizes = [{width: 1700, height: 1040}, {width: 1280, height: 720}];
        for (const size of sizes) {
            await page.setViewportSize(size);
            const fits = await page.evaluate(({ids, pausedOnly}) => {
                const rect = sel => document.querySelector(sel).getBoundingClientRect();
                const content = document.getElementById("inspector-content");
                const box = rect("#inspector-content");
                const buttons = ids.map(id => rect("#" + id));
                const stats = Array.from(document.querySelectorAll(".stat-chip"), el => el.getBoundingClientRect());
                const frame = rect(pausedOnly ? "#view-side" : "#wipe-frame");
                return stats.length === 5 && stats.every((r, i) => r.height > 0 &&
                    r.right <= rect("#tab-feed .feed-pane").left && (!i || r.top >= stats[i-1].bottom)) &&
                    buttons.every((r, i) => r.width > 0 && r.bottom <= rect(".inspector-header").top &&
                        (!i || r.left >= buttons[i-1].right)) &&
                    frame.height > 160 && frame.bottom <= box.bottom &&
                    content.scrollHeight <= content.clientHeight + 1 &&
                    document.documentElement.scrollHeight <= innerHeight + 1;
            }, {ids: actions, pausedOnly});
            assert.ok(fits, "Inspector or action order at " + size.width);
        }
        if (!pausedOnly) await page.locator("#seq-play-btn").click();
        await page.locator('[data-detail="logs"]').click();
        assert.equal(await page.locator("#seq-play-btn").textContent(), "Play");
        assert.ok(await page.locator("#detail-output").isVisible());
        assert.ok(await page.locator("#visual-section").isHidden());
        const paused = await page.locator("#seq-scrubber").inputValue();
        await page.locator("#capture-tab").click();
        assert.equal(await page.locator("#seq-scrubber").inputValue(), paused);
        await select("Sol R08 fixture");
        assert.ok(await page.locator("#capture-tab").isHidden());
        assert.ok(await page.locator("#detail-output").isVisible());
        await page.setViewportSize({width: 390, height: 844});
        await select("Sol R02 fixture");
        assert.ok(await page.locator("#visual-section").isVisible());
        assert.equal(await page.locator("#seq-scrubber").inputValue(), "0");
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
        assert.deepEqual(errors, []);
        console.log("PASS status rail, action order, comparison fit, tab switching and mobile selection");
    }

    async function legacyInspector() {
        // Exercise the older API shape against the same six distinct images.
        // It preserves the source manifest but only returns a primary heatmap.
        const id = receipts.R02.id;
        const path = "**/admin/api/reports/" + id;
        const slot = "reports/" + id + "/burst_7.png";
        let scenario = "full";
        await page.route(path, async route => {
            const response = await route.fetch();
            const body = await response.json();
            const r = body.report;
            r.ps5_model = scenario === "hardware" ? "PS5 Pro" : "Host";
            const d = r.diagnostics;
            const ids = r.frames.map(f => f.id);
            delete r.evidence;
            delete r.frames;
            delete r.paused_relpath;
            delete d.receipt;
            d.capture.paused_attachment = "burst_7";
            d.replay_source_ids = ids;
            d.sender = {items: {zstd: [r.compressed_size, r.compressed_sha256]}};
            r.burst_relpaths = [slot, ...r.burst_relpaths.reverse()];
            r.replay_seq_relpaths.reverse();
            r.triage = {stdout_tail: "replay: mseq frame 6/6 f" + ids[5] + " passes=1 draws=1 gpu=1 ms\n"};
            if (scenario === "unknown") delete d.replay_source_ids;
            if (scenario === "duplicates") r.burst_relpaths.push(r.burst_relpaths[1]);
            if (scenario === "different") d.replay_source_ids[2] = "18446744073709551614";
            if (scenario === "missing") r.burst_relpaths = r.burst_relpaths.filter(x => !x.endsWith("/burst_1.png"));
            if (scenario === "wrong") d.sender.items.zstd[1] = "a".repeat(64);
            if (scenario === "untagged") delete d.capture.paused_attachment;
            await route.fulfill({response, json:body});
        });
        const show = async name => {
            scenario = name;
            await select("Sol R01 fixture");
            await select("Sol R02 fixture");
        };
        await show("hardware");
        assert.equal(await page.locator("#wipe-img-top").getAttribute("alt"), "PS5 capture");
        assert.equal(await page.locator("#seq-source-select option[value=ps5]").textContent(), "PS5 Burst");
        await show("full");
        assert.equal(await page.locator("#wipe-img-top").getAttribute("alt"), "Host capture");
        assert.equal(await page.locator("#view-wipe .wipe-tag.left").textContent(), "Host capture");
        assert.equal(await page.locator("#seq-source-select option[value=ps5]").textContent(), "Host frames");
        assert.equal(await page.locator("#seq-scrubber").getAttribute("max"), "5");
        const paused = page.locator("#insp-badges a").filter({hasText:"Paused screenshot"});
        assert.equal(await paused.getAttribute("href"), "/admin/media/" + slot);
        await inspectFrame(0);
        const image = page.locator("#diff-img");
        const first = await image.getAttribute("src");
        assert.match(first, /^blob:/);
        const diff = page.locator('[data-view="diff"]');
        await diff.click();
        assert.equal(await image.getAttribute("src"), first, "selecting Diff discarded the heatmap");
        for (const width of [1700, 390]) {
            await page.setViewportSize({width, height: width === 390 ? 844 : 1040});
            for (const i of sweep) {
                await choose(i);
                assert.equal(await diff.getAttribute("aria-pressed"), "true");
                assert.ok(await page.locator("#view-wipe").isHidden());
                await inspectFrame(i);
                await checkOverlay(i);
            }
            await page.screenshot({path:"legacy-diff-" + width + ".png"});
        }
        await page.setViewportSize({width:1700,height:1040});
        // Rapid requests must not publish an earlier frame after the last one.
        await page.locator("#seq-scrubber").evaluate(slider => {
            for (const i of [4, 1, 5, 2]) {
                slider.value = String(i);
                slider.dispatchEvent(new Event("input"));
            }
        });
        await inspectFrame(2);
        await checkOverlay(2);
        await page.locator('[data-view="side"]').click();
        await show("missing");
        await choose(1);
        await choose(2);
        assert.equal(await page.locator("#side-img-ps5").getAttribute("src"), null);
        assert.equal(await page.locator("#diff-img").getAttribute("src"), null);
        await choose(3);
        await inspectFrame(3);
        for (const name of ["unknown", "different", "duplicates", "wrong"]) {
            await show(name);
            await page.locator("#seq-scrubber").press(name === "different" ? "Home" : "End");
            if (name === "different") {
                await page.locator("#seq-scrubber").press("ArrowRight");
                await page.locator("#seq-scrubber").press("ArrowRight");
            }
            assert.equal(await page.locator("#diff-img").getAttribute("src"), null);
            assert.doesNotMatch(await page.locator("#metrics-strip").innerText(), /\bMAE:/);
        }
        await show("untagged");
        assert.equal(await paused.count(), 0);
        assert.equal(await page.locator("#seq-scrubber").getAttribute("max"), "8");
        await page.unroute(path);
        assert.deepEqual(errors, []);
        console.log("PASS legacy paused screenshot, six selected heatmaps and uncertain/missing frame guards");
    }

    async function audioInspector() {
        const path = "**/admin/api/reports/" + receipts.R04.id;
        const frames = 96001;
        const pcm = Buffer.alloc(frames * 4);
        pcm.writeInt16LE(-16384, 0);
        pcm.writeInt16LE(8192, 2);
        const data = pcm.toString("base64");
        let scenario;
        await page.route(path, async route => {
            const response = await route.fetch();
            const body = await response.json();
            const {diagnostics, evidence} = body.report;
            const clip = {encoding:"pcm_s16le", sample_rate:48000, channels:2, frames, data};
            diagnostics.audio = {recorded:true, clip};
            if (scenario === "old") diagnostics.audio = {recorded:false};
            if (scenario === "rate") clip.sample_rate = 44100;
            if (scenario === "mono") clip.channels = 1;
            if (scenario === "size") --clip.frames;
            if (scenario === "oversize") clip.frames = 240001;
            if (scenario === "bad") clip.data = data.slice(0,-1) + "!";
            if (scenario === "flag") diagnostics.audio.recorded = false;
            if (scenario === "only") diagnostics.capture.diagnostics_only = true;
            if (scenario === "wrong") evidence.symptom = "input";
            await route.fulfill({response, json:body});
        });
        const show = async name => {
            scenario = name;
            await select("Sol R05 fixture");
            assert.ok(await page.locator("#audio-panel").isHidden());
            await select("Sol R04 fixture");
        };
        const play = page.locator("#audio-play"), seek = page.locator("#audio-seek");
        // Observe the actual stereo buffer and offsets while playing through Web Audio.
        await page.evaluate(() => {
            window.starts = [];
            const start = AudioBufferSourceNode.prototype.start;
            AudioBufferSourceNode.prototype.start = function (...args) {
                const b = this.buffer;
                window.starts.push([b.sampleRate,b.length,b.getChannelData(0)[0],b.getChannelData(1)[0],args[1]]);
                return start.apply(this, args);
            };
        });
        await show("valid");
        assert.ok(await play.isVisible());
        assert.match(await page.locator("#audio-time").textContent(), /0\.00 \/ 2\.00 s/);
        for (const tab of ["logs", "profiler"]) {
            await page.locator('[data-detail="' + tab + '"]').click();
            assert.ok(!(await page.locator("#detail-output").textContent()).includes(data.slice(0,64)));
        }
        assert.deepEqual(await page.evaluate(() => window.starts), []);
        await play.click();
        await page.waitForFunction(() => document.getElementById("audio-seek").valueAsNumber > 0);
        await play.click();
        assert.equal(await play.textContent(), "Play audio");
        await seek.evaluate(slider => {
            slider.value = "48000";
            slider.dispatchEvent(new Event("input"));
        });
        assert.equal(await seek.inputValue(), "48000");
        await play.click();
        assert.deepEqual(await page.evaluate(() => window.starts),
            [[48000,frames,-0.5,0.25,0],[48000,frames,-0.5,0.25,1]]);
        for (const name of ["old", "rate", "mono", "size", "oversize", "bad", "flag", "only", "wrong"]) {
            await show(name);
            assert.ok(await play.isHidden());
            if (name === "wrong") assert.ok(await page.locator("#audio-panel").isHidden());
            else assert.match(await page.locator("#audio-label").textContent(), /No audio clip/);
        }
        await page.unroute(path);
        assert.deepEqual(errors, []);
        console.log("PASS stereo audio, no autoplay, seek, text redaction and clip validation");
    }

    async function checkOverlay(index) {
        const canvas = page.locator("#diff-overlay");
        await canvas.waitFor();
        await canvas.scrollIntoViewIfNeeded();
        const caption = await page.locator("#diff-caption").textContent();
        if (delta) assert.match(caption, /Changed pixels.*Δ > 2/);
        else assert.equal(caption, "Identical RGB");
        const pixels = await canvas.evaluate(c => {
            const rect = c.getBoundingClientRect();
            if (c.width !== 1920 || c.height !== 1080 ||
                rect.width < 150 || rect.height < 80 || rect.left < 0 || rect.right > innerWidth)
                throw new Error("Heatmap clipped or missing");
            const ctx = c.getContext("2d");
            return Array.from({length:6}, (_, i) =>
                [...ctx.getImageData(208 + 288*i, 256 + 544*(i%2), 1, 1).data]);
        });
        for (const [i,p] of pixels.entries()) {
            if (delta && index === i) assert.deepEqual(p, [255,220,0,255]);
            else assert.ok(p[0] === p[1] && p[1] === p[2] && p[0] < 120 && p[3] === 255);
        }
        const toggle = page.locator("#diff-context");
        const raw = page.locator("#diff-img");
        const src = await raw.getAttribute("src");
        await toggle.click();
        assert.ok(await canvas.isHidden());
        assert.ok(await raw.isVisible());
        assert.match(await page.locator("#diff-caption").textContent(), /4×/);
        await toggle.click();
        assert.ok(await canvas.isVisible());
        assert.equal(await raw.getAttribute("src"), src);
    }

    async function checkCards(mode) {
        const inspected = {};
        for (const [caseId, entry] of Object.entries(receipts)) {
            const label = "Sol " + caseId + " fixture";
            await select(label);
            const meta = await page.locator("#insp-meta-line").textContent();
            assert(meta.includes("id=" + entry.id));
            const badges = await page.locator("#insp-badges").innerText();
            if (caseId === "R08") assert.match(badges, /no bundle/i);
            if (caseId === "R07" || caseId === "R08") assert.match(badges, /Prior session/);
            if (entry.evidence?.paused_only) {
                await checkPaused();
            } else if (caseId === "R06" && entry.evidence.paused_fallback) {
                assert.match(badges, /partial/i);
                assert.equal(await page.locator("#side-img-ps5").getAttribute("alt"), "Paused screenshot");
                assert.equal(await page.locator("#diff-img").getAttribute("src"), null);
            } else if (caseId === "R06") {
                assert.doesNotMatch(badges, /partial/i);
                assert.equal(await page.locator("#side-img-ps5").getAttribute("alt"), "Host capture");
                assert.equal(await page.locator("#diff-img").getAttribute("src"), null);
            }
            if (caseId === "R02" && !pausedOnly) {
                const diffs = new Set();
                await page.locator('[data-view="side"]').click();
                for (const i of sweep) {
                    await choose(i);
                    diffs.add(await inspectFrame(i));
                    if (i === 1 || i === 4) await page.screenshot({path: mode + "-pair-" + i + ".png"});
                }
                assert.equal(diffs.size, 6);
                if (delta) console.log("PASS", mode, "six displaced heatmaps and MAEs, forward and reverse");
                await page.locator('[data-view="diff"]').click();
                await page.locator("#diff-img").waitFor();
                await checkOverlay(sweep.at(-1));
                await page.screenshot({path: mode + "-diff.png"});
                await page.locator('[data-view="side"]').click();
            }
            inspected[caseId] = {id: entry.id, badges};
            if (mode === "live") await page.screenshot({path: "live-" + caseId + ".png", fullPage: true});
        }
        assert.deepEqual(errors, []);
        console.log(mode, JSON.stringify(inspected));
    }
}

(async () => {
    const [port, mode, control] = process.argv.slice(2);
    assert(/^\d+$/.test(port) && ["live", "fresh", "gap"].includes(mode));
    assert([undefined, "--delta", "--guest-flicker", "--guest-paused"].includes(control));
    const reader = readline.createInterface({input: process.stdin, terminal: false});
    const lines = reader[Symbol.asyncIterator]();
    const browser = await chromium.launch({headless:true, executablePath:process.env.CHROMIUM_BIN});
    try {
        const page = await browser.newPage({viewport:{width:1700,height:1040}});
        await inspect(page, lines, port, mode, control === "--delta", control === "--guest-flicker" ? 2 : 1,
                      control === "--guest-paused");
    } finally {
        reader.close();
        await browser.close();
    }
})().catch(e => { console.error(e); process.exitCode = 1; });
