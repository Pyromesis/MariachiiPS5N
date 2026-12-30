// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

"use strict";

(() => {
  const CATEGORY_LABELS = {
    graphics: "Graphics",
    flicker: "Flicker",
    performance: "Performance",
    audio_input_softlock: "Audio / Input / Softlock",
    audio: "Audio",
    input: "Input",
    softlock: "Softlock",
    crash: "Crash",
  };

  const state = {
    activeTab: "feed",
    feedItems: [],
    feedRequest: 0,
    feedLoading: false,
    feedCheckedAt: 0,
    reportLink: null,
    selectionRequest: 0,
    clusters: [],
    connectedTesters: [],
    selected: null,       // { kind: "report" | "crash", id: string, detail: object }
    viewMode: "wipe",     // "wipe" | "side" | "diff"
    detailTab: "logs",    // "capture" | "logs" | "profiler" | "vuid" | "crash"
    seqTimer: null,
    seqFrame: 0,
    aiTickets: [],
    selectedTicket: null, // { ticket, markdown, bundle }
    processedTickets: [],
    processedRequest: 0,
    processedDetailRequest: 0,
    selectedProcessed: null, // full detail object from /admin/api/processed/{id}
    procPair: "ps5-new",     // "ps5-new" | "ps5-old" | "old-new"
    procViewMode: "wipe",    // "wipe" | "side" | "diff"
    procSeqTimer: null,
    procSeqFrame: 0,
    mintedIniText: "",
    ws: null,
    wsConnected: false,
    pollTimer: null,
  };

  const $ = (id) => document.getElementById(id);

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function showToast(msg, isError = false) {
    const box = $("toast-container");
    const item = el("div", isError ? "toast error" : "toast", msg);
    box.appendChild(item);
    window.setTimeout(() => {
      item.remove();
    }, 3600);
  }

  function emptyList(container, title, message) {
    const empty = el("div", "list-empty");
    const icon = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    const use = document.createElementNS(icon.namespaceURI, "use");
    use.setAttribute("href", "#inbox");
    icon.setAttribute("aria-hidden", "true");
    icon.classList.add("ico");
    icon.appendChild(use);
    empty.append(icon, el("h3", "", title), el("p", "", message));
    container.replaceChildren(empty);
  }

  // Changes arriving from the live feed must not discard an unfinished edit.
  function syncField(input, value) {
    if (input.value === input.defaultValue) input.value = value;
    input.defaultValue = value;
  }

  function mediaUrl(relpath) {
    if (!relpath) return "";
    const parts = relpath.split("/");
    if (parts.length !== 3) return "";
    const [kind, uuid, filename] = parts;
    if (kind !== "reports" && kind !== "triage") return "";
    return `/admin/media/${encodeURIComponent(kind)}/${encodeURIComponent(uuid)}/${encodeURIComponent(filename)}`;
  }

  async function apiFetch(url, options = {}) {
    const opts = {
      credentials: "same-origin",
      headers: { ...(options.headers || {}) },
      ...options,
    };
    if (opts.body && typeof opts.body === "object" && !(opts.body instanceof FormData)) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(opts.body);
    }
    const resp = await fetch(url, opts);
    if (resp.status === 401) {
      openAuthModal();
      throw new Error(url === "/admin/api/auth" ? "That token didn’t match. Try again." : "Admin authentication required");
    }
    const ct = resp.headers.get("content-type") || "";
    const data = ct.includes("application/json") ? await resp.json() : await resp.text();
    if (!resp.ok) {
      const msg = (data && data.error) ? data.error : `HTTP ${resp.status}`;
      throw new Error(msg);
    }
    return data;
  }

  function openAuthModal() {
    pauseAudio();
    if ($("remove-dialog").open) $("remove-dialog").close();
    if ($("promote-golden-dialog")?.open) $("promote-golden-dialog").close();
    if ($("archive-processed-dialog")?.open) $("archive-processed-dialog").close();
    document.body.classList.add("locked");
    $("auth-modal").classList.remove("hidden");
  }

  function setTokenVisible(visible) {
    const toggle = $("toggle-token");
    const label = visible ? "Hide token" : "Show token";
    $("auth-token-input").type = visible ? "text" : "password";
    toggle.querySelector("use").setAttribute("href", visible ? "#eye-off" : "#eye");
    toggle.title = label;
    toggle.setAttribute("aria-label", label);
  }

  function closeAuthModal() {
    $("auth-form").reset();
    setTokenVisible(false);
    document.body.classList.remove("locked");
    $("auth-modal").classList.add("hidden");
    $("auth-error").classList.add("hidden");
    $("auth-error").textContent = "";
  }

  // ------------------------------------------------------------------
  // Tabs & Header
  // ------------------------------------------------------------------
  function switchTab(tabName) {
    if (tabName !== "feed") pauseAudio();
    if (tabName !== "feed") stopSeqPlayback();
    if (tabName !== "processed") stopProcessedSeqPlayback();
    state.activeTab = tabName;
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tabName);
      btn.setAttribute("aria-pressed", String(btn.dataset.tab === tabName));
    });
    document.querySelectorAll(".tab-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });
    if (tabName === "ai-queue") {
      loadAiQueue();
    } else if (tabName === "processed") {
      loadProcessed({ preserveSelection: true }).catch(() => showToast("Couldn’t refresh processed tickets.", true));
    } else if (tabName === "statistics") {
      loadStatistics();
    } else if (tabName === "testers") {
      loadTestersAndSettings();
    }
  }

  const AVATAR_PALETTE = [
    "#ad2549", "#007866", "#735196", "#ad4d14", "#a63668", "#286796", "#ba3742", "#176566",
  ];

  function beautifyTesterName(raw) {
    const cleaned = String(raw || "Tester").replace(/[_-]+/g, " ").trim();
    if (!cleaned) return "Tester";
    return cleaned.split(/\s+/).map((w) => w.charAt(0).toUpperCase() + w.slice(1)).join(" ");
  }

  function avatarInitials(raw) {
    const parts = beautifyTesterName(raw).split(/\s+/).filter(Boolean);
    if (parts.length >= 2) return (parts[0][0] + parts[1][0]).toUpperCase();
    return (parts[0] || "T").slice(0, 2).toUpperCase();
  }

  function avatarColor(id) {
    const s = String(id || "");
    let hash = 0;
    for (let i = 0; i < s.length; i += 1) {
      hash = ((hash << 5) - hash + s.charCodeAt(i)) | 0;
    }
    return AVATAR_PALETTE[Math.abs(hash) % AVATAR_PALETTE.length];
  }

  function formatRelativeAge(iso, fallbackSec) {
    let sec = null;
    if (iso) {
      const ms = Date.parse(iso);
      if (Number.isFinite(ms)) sec = Math.max(0, Math.floor((Date.now() - ms) / 1000));
    }
    if (sec === null && Number.isFinite(fallbackSec)) sec = Math.max(0, Math.floor(fallbackSec));
    if (sec === null) return "-";
    if (sec < 5) return "just now";
    if (sec < 60) return `${sec}s ago`;
    if (sec < 3600) return `${Math.floor(sec / 60)}m ago`;
    if (sec < 86400) return `${Math.floor(sec / 3600)}h ago`;
    return `${Math.floor(sec / 86400)}d ago`;
  }

  function makeShortIdChip(shortId, fullId) {
    const sid = shortId || String(fullId || "").slice(0, 8) || "unknown";
    const chip = el("button", "tester-id-chip mono", `#${sid}`);
    chip.type = "button";
    chip.title = fullId ? `Copy full ID: ${fullId}` : `ID #${sid}`;
    chip.addEventListener("click", async (e) => {
      e.stopPropagation();
      const value = fullId || sid;
      try {
        await navigator.clipboard.writeText(value);
        showToast(`Copied tester ID ${value}`);
      } catch (_err) {
        showToast(`Tester ID: ${value}`);
      }
    });
    return chip;
  }

  function renderPresenceBar() {
    const list = state.connectedTesters || [];
    const countEl = $("top-online-count");
    const labelEl = $("presence-count-label");
    const cardsEl = $("presence-cards");
    if (countEl) countEl.textContent = String(list.length);
    if (labelEl) labelEl.textContent = `${list.length} online`;
    if (!cardsEl) return;

    if (list.length === 0) {
      cardsEl.replaceChildren(el("span", "muted presence-empty", "No testers connected right now."));
      return;
    }

    const frag = document.createDocumentFragment();
    for (const t of list) {
      const card = el("div", "presence-card");

      const avatarWrap = el("div", "tester-avatar-wrap");
      const avatar = el("div", "tester-avatar", avatarInitials(t.name));
      avatar.style.background = avatarColor(t.id);
      const dot = el("span", "presence-dot");
      avatarWrap.append(avatar, dot);

      const info = el("div", "presence-info");
      const head = el("div", "presence-head-row");
      head.appendChild(el("span", "tester-display-name", beautifyTesterName(t.name)));
      head.appendChild(makeShortIdChip(t.short_id, t.id));
      info.appendChild(head);

      const act = el("div", "presence-activity-row");
      if (t.session_state === "playing") {
        const gameLabel = t.current_title ? `Playing: ${t.current_title}` : "Playing a game";
        act.appendChild(el("span", "badge activity-playing", gameLabel));
        if (t.current_program_id) {
          act.appendChild(el("span", "badge neutral mono", t.current_program_id));
        }
      } else {
        act.appendChild(el("span", "badge activity-menu", "In Home Menu"));
      }
      info.appendChild(act);

      const meta = el("div", "presence-meta-row");
      if (t.last_sim_fat_slim) {
        meta.appendChild(el("span", "badge warn", "Fat/Slim Sim"));
      } else if (t.last_ps5_model) {
        meta.appendChild(el("span", "badge neutral", t.last_ps5_model));
      }
      if (t.last_git_rev) {
        meta.appendChild(el("span", "mono muted", t.last_git_rev));
      }
      meta.appendChild(el("span", "muted", formatRelativeAge(t.presence_updated_at || t.last_seen_at, t.seen_seconds_ago)));
      info.appendChild(meta);

      card.append(avatarWrap, info);
      frag.appendChild(card);
    }
    cardsEl.replaceChildren(frag);
  }

  function updateSummaryBar(summary) {
    if (!summary) return;
    $("top-min-rev").textContent = summary.min_git_rev ? `${summary.min_git_rev}+` : "Any";
    $("top-reports").textContent = String(summary.reports_total ?? 0);
    $("top-crashes").textContent = String(summary.crashes_total ?? 0);
    $("top-triage-pending").textContent = String(summary.triage_pending ?? 0);
    $("badge-ai-count").textContent = String(summary.ai_queue_pending ?? 0);
    if ($("badge-processed-count")) {
      $("badge-processed-count").textContent = String(summary.ai_processed_unbanked ?? 0);
    }
    if (Array.isArray(summary.connected_testers)) {
      state.connectedTesters = summary.connected_testers;
      renderPresenceBar();
    } else if (summary.connected_count !== undefined && $("top-online-count")) {
      $("top-online-count").textContent = String(summary.connected_count);
    }
  }

  // ------------------------------------------------------------------
  // Live Feed
  // ------------------------------------------------------------------
  async function loadFeed(background = false) {
    const request = ++state.feedRequest;
    state.feedLoading = true;
    try {
      await updateFeed(request, background && state.feedCheckedAt > 0);
      if (request === state.feedRequest) state.feedCheckedAt = Date.now();
    } catch (error) {
      if (request !== state.feedRequest) return;
      state.feedCheckedAt = 0;
      throw error;
    } finally {
      if (request === state.feedRequest) state.feedLoading = false;
    }
  }

  async function updateFeed(request, skipUnchanged) {
    const params = new URLSearchParams();
    const cat = $("filter-category").value;
    const model = $("filter-model").value;
    const vet = $("filter-vet").value;
    const search = $("filter-search").value.trim();
    if (cat) params.set("category", cat);
    if (model) params.set("ps5_model", model);
    if (vet) params.set("vet_status", vet);
    if (search) params.set("search", search);

    const data = await apiFetch(`/admin/api/feed?${params.toString()}`, {cache:"no-store"});
    if (request !== state.feedRequest) return;
    $("clear-filters").classList.toggle("hidden", !params.size);
    if (Array.isArray(data.connected_testers)) {
      state.connectedTesters = data.connected_testers;
      renderPresenceBar();
    }
    updateSummaryBar(data.summary);
    state.clusters = data.clusters || [];

    const combined = [];
    for (const r of data.reports || []) {
      if (model && r.ps5_model !== model) continue;
      combined.push({ kind: "report", ts: r.created_at, item: r });
    }
    for (const c of data.crashes || []) {
      if (model && c.ps5_model !== model) continue;
      combined.push({ kind: "crash", ts: c.created_at, item: c });
    }
    combined.sort((a, b) => (b.ts || "").localeCompare(a.ts || ""));
    const link = state.reportLink;
    // A quiet reconciliation should not re-download the selected recording
    // or interrupt the inspector when nothing has changed.
    if (skipUnchanged && !link?.pending && JSON.stringify(combined) === JSON.stringify(state.feedItems)) return;
    state.feedItems = combined;
    renderFeedList();

    // A link can arrive before the multipart report has committed. Keep it
    // pending across the initial feed, WebSocket hello and later refreshes.
    if (link?.pending && combined.some(x => x.kind === "report" && x.item.id === link.id)) {
      if (link.opening) return;
      link.opening = true;
      try {
        await selectFeedItem("report", link.id);
        if (state.selected?.id === link.id) link.pending = false;
      } catch {
        if (link === state.reportLink && !link.warned) {
          link.warned = true;
          showToast("Couldn’t open the linked report. Retrying…", true);
        }
      } finally {
        link.opening = false;
      }
    } else if (state.selected) {
      const still = combined.find((x) => x.kind === state.selected.kind && x.item.id === state.selected.id);
      if (still) {
        await selectFeedItem(state.selected.kind, state.selected.id, false);
      } else {
        state.selected = null;
        stopSeqPlayback();
        renderInspector();
      }
    }
  }

  function reportType(item) {
    if (item.category !== "audio_input_softlock") return item.category;
    const symptom = item.symptom ?? item.evidence?.symptom ?? item.diagnostics?.capture?.symptom;
    return ["audio", "input", "softlock"].includes(symptom) ? symptom : item.category;
  }

  function renderFeedList() {
    const list = $("feed-list");
    const items = state.feedItems;
    $("feed-count").textContent = String(items.length);

    if (items.length === 0) {
      if ($("clear-filters").classList.contains("hidden")) {
        emptyList(list, "No reports yet", "New reports and crashes will appear here.");
      } else {
        emptyList(list, "No matches", "Try another search or clear your filters.");
      }
      return;
    }

    const frag = document.createDocumentFragment();
    for (const entry of items) {
      const it = entry.item;
      const isReport = entry.kind === "report";
      const cat = isReport ? reportType(it) : "crash";

      const card = el("button", "feed-card");
      card.type = "button";
      card.dataset.receipt = it.id;
      card.title = (isReport ? "Report " : "Crash ") + it.id;
      if (state.selected && state.selected.kind === entry.kind && state.selected.id === it.id) {
        card.classList.add("selected");
      }
      card.setAttribute("aria-pressed", String(card.classList.contains("selected")));
      card.addEventListener("click", () => {
        if (state.reportLink) state.reportLink.pending = false;
        selectFeedItem(entry.kind, it.id, true).catch(() => showToast("Couldn’t open this item.", true));
      });

      const top = el("span", "feed-card-top");
      const badges = el("span", "badge-row");
      const label = el("span", `badge cat-${cat}`, CATEGORY_LABELS[cat] || cat);
      if (cat === "audio" && Number.isSafeInteger(it.audio_frames)) {
        if (it.audio_frames > 0 && it.audio_frames <= 240000) {
          label.classList.add("has-recording");
          label.textContent = "Audio · " + (it.audio_frames / 48000).toFixed(2) + " s";
          label.title = "Open this report to play the recording";
        } else if (it.status === "done" || it.status === "partial") {
          label.textContent = "Audio · No clip";
        }
      }
      badges.appendChild(label);
      if (it.sim_fat_slim) {
        badges.appendChild(el("span", "badge warn", "Fat/Slim Sim"));
      } else if (it.ps5_model) {
        badges.appendChild(el("span", "badge neutral", it.ps5_model));
      }
      if (!isReport && (it.cluster_hits || 0) > 1) {
        badges.appendChild(el("span", "badge bad", `${it.cluster_hits}x cluster`));
      }
      if (isReport && (it.vuid_count || 0) > 0) {
        badges.appendChild(el("span", "badge bad", `${it.vuid_count} VUID`));
      }
      if (isReport && (it.nan_count || 0) > 0) {
        badges.appendChild(el("span", "badge bad", `${it.nan_count} NaN`));
      }
      if (isReport && ["receiving", "partial", "rejected", "canceled", "interrupted"].includes(it.status)) {
        badges.appendChild(el("span", "badge warn", it.status));
      } else if (isReport && it.status === "done" && !it.evidence &&
          /^(Graphics|Performance|Flicker|Audio|Input|Softlock|Audio \/ Input \/ Softlock) \(partial\)\. (Paused image only\.|Diagnostics only\.|\d+\/[16] native frames?\.)/.test(it.notes)) {
        // Older hubs only include the tester's capture summary in the inbox.
        badges.appendChild(el("span", "badge warn", "Partial · tester"));
      }
      if (it.vet_status && it.vet_status !== "open") {
        badges.appendChild(el("span", "badge good", it.vet_status));
      }
      top.appendChild(badges);
      if (it.triage_status && it.triage_status !== "none") {
        top.appendChild(el("span", "badge neutral", it.triage_status));
      }

      const titleText = isReport
        ? (it.title || `${CATEGORY_LABELS[cat] || cat} report (${it.id.slice(0, 8)})`)
        : (it.title || `${it.fault_kind} @ ${it.fault_addr}`);
      const titleEl = el("span", "feed-card-title", titleText);

      const metaEl = el("span", "feed-card-meta");
      metaEl.appendChild(el("span", "mono", it.git_rev || "no-rev"));
      metaEl.appendChild(el("span", "", `by ${it.tester_name || "unknown"}`));
      const time = el("time", "", formatRelativeAge(it.created_at));
      time.title = (it.created_at || "").replace("T", " ").replace("Z", " UTC");
      metaEl.appendChild(time);

      card.append(top, titleEl, metaEl);
      frag.appendChild(card);
    }
    list.replaceChildren(frag);
  }

  // ------------------------------------------------------------------
  // Inspector & Visual Compare
  // ------------------------------------------------------------------
  function highlightCard(list, index, target) {
    Array.from(list.children).forEach((card, i) => {
      card.classList.toggle("selected", i === index);
      card.setAttribute("aria-pressed", String(i === index));
    });
    target.scrollTop = 0;
    if (window.matchMedia("(max-width: 820px)").matches) {
      target.closest(".inspector-pane").scrollIntoView({ block: "start" });
      target.focus({ preventScroll: true });
    }
  }

  async function selectFeedItem(kind, id, stopSeq = true) {
    const request = stopSeq ? ++state.selectionRequest : state.selectionRequest;
    const feed = state.feedRequest;
    const previous = state.selected;
    if (stopSeq) stopSeqPlayback();
    const endpoint = kind === "report" ? `/admin/api/reports/${id}` : `/admin/api/crashes/${id}`;
    const res = await apiFetch(endpoint);
    if (request !== state.selectionRequest ||
        (!stopSeq && (feed !== state.feedRequest || state.selected !== previous))) return;
    const index = state.feedItems.findIndex((x) => x.kind === kind && x.item.id === id);
    if (index < 0) return;
    const detail = kind === "report" ? res.report : res.crash;
    if (kind === "report" && !Array.isArray(detail.frames)) readLegacyCapture(detail);
    if (previous?.kind !== kind || previous?.id !== id) {
      $("vet-hint-input").value = detail.vet_hint || "";
      $("merge-target-input").value = "";
      state.detailTab = kind === "report" && inspectorFrames(detail).length ? "capture" : "logs";
      showExact = false;
      $("detail-output").scrollTop = 0;
      state.seqFrame = 0;
    } else if (kind === "report") {
      const oldId = previous.detail.frames?.[state.seqFrame]?.id;
      const found = oldId ? detail.frames?.findIndex(f => f.id === oldId) : -1;
      if (found >= 0) state.seqFrame = found;
    }
    state.selected = { kind, id, detail };
    renderInspector();
    if (stopSeq) highlightCard($("feed-list"), index, $("inspector-content"));
  }

  function setViewMode(mode, paired, hasImage, hasDiff) {
    // A pending replay must never be represented by a second copy of the capture.
    if (paired !== undefined) state.views = { wipe: paired, side: hasImage, diff: hasDiff };
    const available = state.views;
    if (!available[mode]) mode = available.wipe ? "wipe" : available.diff ? "diff" : "side";
    document.querySelectorAll(".mode-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === mode);
      b.classList.toggle("hidden", !available[b.dataset.view]);
      b.setAttribute("aria-pressed", String(b.dataset.view === mode));
    });
    const multipleViews = available.wipe || (available.diff && available.side);
    const showSequence = Number($("seq-scrubber").max) > 0;
    $("view-switch").classList.toggle("hidden", !multipleViews);
    $("seq-play-btn").classList.toggle("hidden", !showSequence);
    $("seq-scrubber").classList.toggle("hidden", !showSequence);
    $("seq-source-select").classList.toggle("hidden", !showSequence || mode !== "wipe");
    $("seq-controls").classList.remove("hidden");
    $("visual-toolbar").classList.remove("hidden");
    $("view-wipe").classList.toggle("hidden", mode !== "wipe");
    $("view-side").classList.toggle("hidden", mode !== "side");
    $("view-diff").classList.toggle("hidden", mode !== "diff");
    if (!showSequence) stopSeqPlayback();
  }

  function updateWipePercent(pct) {
    const clamped = Math.max(0, Math.min(100, Number(pct) || 0));
    $("wipe-range").value = String(clamped);
    $("wipe-frame").style.setProperty("--split", `${clamped}%`);
  }

  function stopSeqPlayback() {
    if (state.seqTimer !== null) {
      window.clearInterval(state.seqTimer);
      state.seqTimer = null;
    }
    const btn = $("seq-play-btn");
    if (btn) btn.textContent = "Play";
  }

  function applySeqFrame(idx) {
    clearLocalDiff();
    const sel = state.selected;
    if (!sel || sel.kind !== "report") return;
    const d = sel.detail;
    const frames = inspectorFrames(d);
    const maxCount = frames.length;
    if (!maxCount) return;
    const fidx = Math.max(0, Math.min(idx, maxCount - 1));
    state.seqFrame = fidx;
    $("seq-scrubber").value = String(fidx);
    const frame = frames[fidx];
    const position = maxCount > 1 ? `${fidx + 1} / ${maxCount}` : "";
    $("seq-frame-label").textContent = [position, frame.id && `Frame ${frame.id}`, frame.issue]
      .filter(Boolean).join(" · ");

    const ps5Url = mediaUrl(frame.native);
    const repUrl = mediaUrl(frame.replay);
    const diffUrl = mediaUrl(frame.diff);
    const host = d.ps5_model === "Host";
    const sourceLabel = frame.paused ? "Paused screenshot" : host ? "Host capture" : "PS5 capture";
    $("wipe-img-top").alt = sourceLabel;
    $("view-wipe").querySelector(".wipe-tag.left").textContent = sourceLabel;
    $("seq-source-select").querySelector('[value="ps5"]').textContent = host ? "Host frames" : "PS5 Burst";
    $("side-img-ps5").alt = sourceLabel;
    $("side-img-ps5").parentElement.querySelector(".side-label").textContent = sourceLabel;
    $("side-img-ps5").parentElement.classList.toggle("hidden", !ps5Url);
    $("side-img-replay").parentElement.classList.toggle("hidden", !repUrl);
    for (const [id, url] of [
      ["wipe-img-top", ps5Url], ["side-img-ps5", ps5Url],
      ["wipe-img-base", repUrl], ["side-img-replay", repUrl], ["diff-img", diffUrl],
    ]) {
      if (!url) $(id).removeAttribute("src");
      else if ($(id).getAttribute("src") !== url) $(id).src = url;
    }
    const metrics = frame.metrics || {};
    const pills = [];
    for (const [name, value, suffix] of [
      ["MAE", metrics.mae, ""], ["Difference", metrics.diff_pct, "%"], ["PSNR", metrics.psnr_db, " dB"],
      ["VUIDs", d.vuid_count, ""], ["NaNs", d.nan_count, ""], ["tMAE", d.tmae, ""], ["alt_px", d.alt_px, ""],
    ]) {
      if (value != null) pills.push(el("span", "metric-pill", `${name}: ${value}${suffix}`));
    }
    $("metrics-strip").replaceChildren(...pills);
    const hasDiff = Boolean(diffUrl || frame.localComparison);
    setViewMode(state.viewMode, Boolean(ps5Url && repUrl), Boolean(ps5Url || repUrl), hasDiff);
    if (!hasDiff) return;
    diffPending = true;
    $("diff-caption").textContent = "Comparing pixels…";
    if (frame.localComparison) compareLocalPair(diffGeneration);
    else finishDiff(diffGeneration);
  }

  // An older worker saved only the first difference image. Compare the two
  // original PNGs in the private viewer. Never write generated results to a ticket.
  let diffGeneration = 0;
  let diffObject = "";
  let diffPending = false;
  let showExact = false;
  let contextLabel = "";
  function clearLocalDiff() {
    ++diffGeneration;
    diffPending = false;
    contextLabel = "";
    $("diff-img").classList.toggle("hidden", true);
    $("diff-overlay").classList.toggle("hidden", true);
    $("diff-context").classList.toggle("hidden", true);
    $("diff-caption").classList.toggle("highlight", false);
    if (diffObject) {
      URL.revokeObjectURL(diffObject);
      $("diff-img").removeAttribute("src");
      diffObject = "";
    }
  }

  function presentDiff() {
    const context = Boolean(contextLabel) && !showExact;
    $("diff-overlay").classList.toggle("hidden", !context);
    $("diff-img").classList.toggle("hidden", false);
    $("diff-img").setAttribute("aria-hidden", String(context));
    $("diff-context").classList.toggle("hidden", !contextLabel);
    $("diff-context").textContent = context ? "Exact 4×" : "Show context";
    $("diff-context").setAttribute("aria-pressed", String(!context));
    $("diff-caption").textContent = context ? contextLabel : "Pixel difference · 4×";
    $("diff-caption").classList.toggle("highlight", context && contextLabel.startsWith("Changed"));
  }

  // The worker and the local comparison both encode max RGB delta as
  // red = min(255, 8 * delta). Keep the exact image and its metrics untouched.
  function drawDiffContext(raw, native) {
    const w = raw.naturalWidth, h = raw.naturalHeight;
    if (!w || !h || w > 1920 || h > 1080 ||
        native.naturalWidth !== w || native.naturalHeight !== h) return "";
    const canvas = $("diff-overlay");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d", {willReadFrequently:true});
    ctx.globalCompositeOperation = "copy";
    ctx.drawImage(raw, 0, 0);
    const heat = ctx.getImageData(0, 0, w, h).data;
    ctx.drawImage(native, 0, 0);
    const image = ctx.getImageData(0, 0, w, h), pixels = image.data;
    let peak = 0;
    for (let i = 0; i < pixels.length; i += 4) {
      peak = Math.max(peak, heat[i]);
      if (heat[i] > 16) {
        pixels[i] = 255;
        pixels[i+1] = 220;
        pixels[i+2] = 0;
      } else {
        const gray = (pixels[i]*3 + pixels[i+1]*6 + pixels[i+2]) / 22;
        pixels[i] = pixels[i+1] = pixels[i+2] = gray;
      }
      pixels[i+3] = 255;
    }
    ctx.putImageData(image, 0, 0);
    return peak > 16 ? "Changed pixels · Δ > 2" : peak ? "All RGB differences ≤ 2" : "Identical RGB";
  }

  function diffUnavailable(generation) {
    if (generation !== diffGeneration) return;
    diffPending = false;
    $("diff-caption").textContent = "Comparison unavailable";
    $("seq-frame-label").textContent += " · Comparison unavailable";
  }

  async function finishDiff(generation) {
    const raw = $("diff-img"), native = $("side-img-ps5");
    try {
      await raw.decode();
    } catch {
      diffUnavailable(generation);
      return;
    }
    if (generation !== diffGeneration) return;
    try {
      await native.decode();
      if (generation !== diffGeneration) return;
      contextLabel = drawDiffContext(raw, native);
    } catch {
      // The exact heatmap can still be shown if its context is unavailable.
    }
    if (generation !== diffGeneration) return;
    diffPending = false;
    presentDiff();
  }

  async function compareLocalPair(generation) {
    try {
      const a = $("side-img-ps5"), b = $("side-img-replay");
      await Promise.all([a.decode(), b.decode()]);
      if (generation !== diffGeneration) return;
      const w = a.naturalWidth, h = a.naturalHeight;
      if (w !== b.naturalWidth || h !== b.naturalHeight || !w || !h || w > 1920 || h > 1080)
        throw new Error("Image dimensions");
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d", {willReadFrequently:true});
      ctx.globalCompositeOperation = "copy";
      ctx.drawImage(a, 0, 0);
      const heat = ctx.getImageData(0, 0, w, h), x = heat.data;
      ctx.drawImage(b, 0, 0);
      const y = ctx.getImageData(0, 0, w, h).data;
      let sum = 0, changed = 0;
      // Same RGB threshold and channel ramp as the replay worker.
      for (let i = 0; i < x.length; i += 4) {
        if (x[i+3] !== 255 || y[i+3] !== 255) throw new Error("Non-opaque input");
        const r = Math.abs(x[i] - y[i]), g = Math.abs(x[i+1] - y[i+1]), b = Math.abs(x[i+2] - y[i+2]);
        sum += r + g + b;
        const peak = Math.max(r, g, b);
        if (peak > 2) ++changed;
        const v = Math.min(255, peak * 4);
        x[i] = 2*v;
        x[i+1] = 2*(v-85);
        x[i+2] = 3*(v-170);
      }
      ctx.putImageData(heat, 0, 0);
      const png = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
      if (generation !== diffGeneration) return;
      if (!png) throw new Error("PNG unavailable");
      diffObject = URL.createObjectURL(png);
      $("diff-img").src = diffObject;
      const strip = $("metrics-strip");
      strip.prepend(el("span","metric-pill","MAE: " + Number((sum/(3*w*h)).toFixed(6))),
                    el("span","metric-pill","Difference: " + Number((100*changed/(w*h)).toFixed(6)) + "%"));
      await finishDiff(generation);
    } catch {
      diffUnavailable(generation);
    }
  }

  function readLegacyCapture(d) {
    const meta = d.diagnostics, capture = meta?.capture;
    if (!capture || !Array.isArray(capture.native_frame_ids)) return;
    const tagged = capture.paused_attachment === "burst_7" && !capture.paused_fallback &&
      capture.native_frame_ids.length <= 8;
    const paused = "reports/" + d.id + "/burst_7.png";
    if (tagged) {
      const extra = d.burst_relpaths || [];
      if (extra.filter(p => p === paused).length === 1) d.paused_relpath = paused;
      d.burst_relpaths = extra.filter(p => p !== paused);
    }
    const frames = inspectorFrames(d);
    const native = capture.native_frame_ids;
    const source = meta.replay_source_ids;
    const pausedOnly = capture.paused_only === true && !capture.diagnostics_only;
    const reqFrames = Number.isInteger(capture.requested_frames) &&
      capture.requested_frames >= 6 && capture.requested_frames <= 60 ? capture.requested_frames : 6;
    const expected = capture.diagnostics_only || pausedOnly ? 0 : d.category === "flicker" ? reqFrames : 1;
    const valid = id => typeof id === "string" && /^(0|[1-9]\d{0,19})$/.test(id) &&
      BigInt(id) < (1n << 64n);
    const manifest = meta.sender?.items?.zstd;
    // The ordinal belongs to the archive whose digest the receiver checked.
    // An older log may have been truncated. Any surviving line must agree.
    const bound = d.triage_status === "done" && d.completed_at && Array.isArray(source) &&
      source.length === expected && source.every(valid) && new Set(source).size === expected &&
      Array.isArray(manifest) && manifest[0] === d.compressed_size &&
      /^[0-9a-f]{64}$/.test(manifest[1]) && manifest[1] === d.compressed_sha256;
    const logged = new Map();
    for (const line of String(d.triage?.stdout_tail || "").split("\n")) {
      const m = /^replay: mseq frame (\d{1,2})\/(\d{1,2}) f(\d{1,20}) /.exec(line);
      if (!m) continue;
      const index = Number(m[1]) - 1;
      logged.set(index, logged.has(index) || Number(m[2]) !== expected ? null : m[3]);
    }
    let count = 0, replays = 0, pairs = 0;
    for (const [i, f] of frames.entries()) {
      f.paused = i === 0 && capture.paused_fallback === true;
      if (f.native && !f.paused) ++count;
      if (f.replay) ++replays;
      const id = native[i];
      if (!f.paused && valid(id) && native.indexOf(id) === native.lastIndexOf(id)) f.id = id;
      f.diff = "";
      f.metrics = {};
      if (f.paused) f.issue = "Paused screenshot";
      if (!bound || !f.id || !f.native || !f.replay || source[i] !== f.id ||
          (logged.has(i) && logged.get(i) !== f.id)) continue;
      f.issue = "Source IDs · browser comparison";
      f.localComparison = true;
      ++pairs;
    }
    d.frames = frames;
    const needsReplay = capture.requested_payload !== "none" && !capture.diagnostics_only;
    const missingPause = pausedOnly && !(frames[0]?.paused && frames[0]?.native);
    const reason = capture.capture_error || (missingPause || (tagged && !d.paused_relpath) ? "Paused screenshot missing" :
      pausedOnly && d.payload_type && d.payload_type !== "none" ? "Unexpected replay capture" :
      count !== expected ? "Incomplete capture" : needsReplay && d.triage_status === "done" && pairs !== expected
      ? "Replay pairing unverified" : "");
    d.evidence = {
      uploaded: Boolean(d.completed_at), partial: Boolean(reason), reason,
      native_frames: count, requested_frames: expected, replayed_frames: replays,
      compared_frames: 0, browser_pairs: pairs, symptom: capture.symptom, paused_only: pausedOnly,
      requested_payload: capture.requested_payload, diagnostics_only: capture.diagnostics_only,
    };
  }

  function inspectorFrames(d) {
    if (Array.isArray(d.frames)) return d.frames;
    // A dashboard served against an older API can only show unverified ordinals.
    const native = [d.screenshot_relpath], replay = [];
    function addSlot(list, index, path) {
      // A repeated ordinal is ambiguous. Do not substitute another attachment.
      list[index] = Object.hasOwn(list, index) ? null : path;
    }
    for (const path of d.burst_relpaths || []) {
      const slot = /(?:^|\/)burst_([0-9]|[1-4][0-9]|5[0-8])\.png$/.exec(path);
      if (slot) addSlot(native, Number(slot[1]) + 1, path);
    }
    for (const path of d.replay_seq_relpaths || []) {
      const slot = /(?:^|\/)replay_f([0-9]{2})\.png$/.exec(path);
      if (slot) addSlot(replay, Number(slot[1]), path);
    }
    if (!replay.length && d.replay_relpath) replay.push(d.replay_relpath);
    if (!native.some(Boolean) && !replay.some(Boolean)) return [];
    return Array.from({length: Math.max(native.length, replay.length)}, (_, i) => {
      const issues = ["Legacy", "frame IDs unverified"];
      if (!native[i]) issues.push(native[i] === null ? "Duplicate native" : "Missing native");
      if (!replay[i] && replay.length) issues.push(replay[i] === null ? "Duplicate replay" : "Missing replay");
      const primary = i === 0 && native[i] && replay[i];
      return {native: native[i] || "", replay: replay[i] || "", diff: primary ? d.diff_relpath : "",
              issue: issues.join(" · "), metrics: primary ? d : {}};
    });
  }

  function storageFor({kind, detail}) {
    const record = kind === "crash" && detail.kind === "unclean_exit";
    const dir = kind === "report" ? "reports/" + detail.id : "crashes/" + detail.id + ".mcrash";
    return {
      path:detail.storage_path || (record ? "" : dir),
      replay:detail.triage_path || (!detail.storage_path && detail.replay_relpath ? "triage/" + detail.id : ""),
      record, relative:!detail.storage_path
    };
  }

  function renderLocation() {
    const {path, record, relative, replay} = storageFor(state.selected);
    $("disk-label").textContent = record ? "Database record" : relative ? "Hub folder" : "On disk";
    $("disk-path").textContent = path;
    $("disk-copy").disabled = !path;
    $("disk-copy").title = path ? "Copy " + path : "No separate attachment";
    $("disk-triage").classList.toggle("hidden", !replay);
    $("disk-triage").title = replay;
    $("disk-delete").textContent = state.selected.kind === "report" ? "Delete report" : "Delete crash";
    $("disk-delete").title = relative ? "Requires an updated private hub" : "Review files before deleting";
  }

  async function copyLocation(key) {
    if (!state.selected) return;
    const path = storageFor(state.selected)[key];
    if (!path) return;
    try {
      await navigator.clipboard.writeText(path);
      showToast("Location copied");
    } catch {
      showToast(path);
    }
  }

  let removal = null;
  async function reviewRemoval() {
    if (!state.selected || removal) return;
    const {kind, detail} = state.selected;
    const url = "/admin/api/" + (kind === "report" ? "reports/" : "crashes/") + encodeURIComponent(detail.id);
    const review = {id:detail.id, kind, url, sending:false};
    removal = review;
    pauseAudio();
    stopSeqPlayback();
    $("remove-heading").textContent = "Delete " + kind + "?";
    $("remove-title").textContent = $("insp-title").textContent;
    $("remove-message").textContent = "Checking files…";
    $("remove-path").textContent = detail.id;
    $("remove-confirm").disabled = true;
    $("remove-confirm").classList.add("hidden");
    $("remove-cancel").disabled = false;
    $("remove-cancel").textContent = "Close";
    $("remove-dialog").showModal();
    if (!detail.storage_path) {
      $("remove-message").textContent = "This hub needs an update to delete files. Dismiss keeps the files on disk.";
      return;
    }
    try {
      const {preview:p} = await apiFetch(url + "/delete-preview", {cache:"no-store"});
      if (removal !== review) return;
      if (p.id !== review.id || !p.revision || p.storage_path !== detail.storage_path) throw new Error();
      $("remove-path").textContent = [p.id, p.storage_path, p.triage_path].filter(Boolean).join("\n");
      if (p.blockers.length) {
        $("remove-message").textContent = "Deletion unavailable.\n" + p.blockers.join("\n");
        return;
      }
      const bytes = p.bytes < 1048576 ? Math.ceil(p.bytes / 1024) + " KiB" :
        (p.bytes / 1048576).toFixed(1) + " MiB";
      const text = [p.metadata_only ? "Only this record will be removed. The database stays in place." :
        "This permanently removes the record and " + p.files + (p.files === 1 ? " file" : " files") + " (" + bytes + ")."];
      if (p.ai_tickets) text.push("Linked, closed AI tickets will also be removed.");
      if (p.golden_preserved) text.push("The Golden Bank copy stays in place.");
      if (p.cluster_remaining > 0) text.push("Other crashes in this group will stay in place.");
      text.push("Tester totals are kept. This cannot be undone.");
      $("remove-message").textContent = text.join("\n");
      $("remove-cancel").textContent = "Cancel";
      $("remove-confirm").classList.remove("hidden");
      $("remove-confirm").disabled = false;
      review.revision = p.revision;
    } catch {
      if (removal === review) $("remove-message").textContent = "Couldn’t verify files. Close this window and refresh the inbox.";
    }
  }

  async function confirmRemoval() {
    const review = removal;
    if (!review?.revision || review.sending || review.id !== state.selected?.id ||
        review.kind !== state.selected?.kind) {
      if (review && !review.sending) $("remove-dialog").close();
      return;
    }
    review.sending = true;
    $("remove-confirm").disabled = $("remove-cancel").disabled = true;
    $("remove-message").textContent = "Removing this " + review.kind + "…";
    let result;
    try {
      result = await apiFetch(review.url, {method:"DELETE",
        body:{confirm_id:review.id, revision:review.revision}});
      if (!result.deleted || result.id !== review.id) throw new Error();
    } catch {
      if (removal === review) {
        review.sending = false;
        review.revision = "";
        $("remove-cancel").disabled = false;
        $("remove-cancel").textContent = "Close";
        $("remove-message").textContent = "Deletion could not be confirmed. Refresh the inbox and review the files again.";
      }
      return;
    }
    $("remove-dialog").close();
    if (state.selected?.id === review.id && state.selected.kind === review.kind) {
      ++state.selectionRequest;
      state.selected = null;
      renderInspector();
    }
    showToast(result.cleanup_pending ? "Removed from the inbox. File cleanup is pending." :
      review.kind === "report" ? "Report deleted" : "Crash deleted");
    await Promise.all([loadFeed(), loadAiQueue()]).catch(() => showToast("Refresh to update the inbox.", true));
  }

  function crashContextLabel(detail) {
    if (detail.kind === "mcrash" && detail.meta?.context_status === "orphaned") {
      return detail.meta.prior_session ? "Orphaned crash · session inferred" : "Orphaned crash · no session";
    }
    return detail.meta?.prior_session ? "Prior session" : "Prior session unknown";
  }

  function selectedInputs(detail) {
    const d = detail.diagnostics;
    if (d?.capture?.diagnostics_only || detail.evidence?.diagnostics_only) return "";
    const input = d?.step_input;
    if (!Number.isInteger(input?.frames) ||
        (input.frames !== 1 && (input.frames < 6 || input.frames > 60))) return "";
    const dir = ["", "right", "up-right", "up", "up-left", "left", "down-left", "down", "down-right"];
    const {buttons, frames, dpad, left, right} = input;
    if (!Number.isInteger(buttons) || buttons < 0 || buttons > 65535 ||
        ![dpad, left, right].every(i => Number.isInteger(i) && i >= 0 && i < dir.length)) return "";
    const parts = [];
    for (const [name, i] of [["D-pad", dpad], ["Left stick", left], ["Right stick", right]]) {
      if (i) parts.push(name + " " + dir[i]);
    }
    ["A", "B", "X", "Y", "L3", "R3", "L", "R", "ZL", "ZR", "+", "−"].forEach((key, bit) => {
      if (buttons & (1 << bit)) parts.push(key);
    });
    return "Selected inputs · " + frames + (frames === 1 ? " frame · " : " frames · ") +
      (parts.length ? parts.join(" · ") : "Neutral");
  }

  function renderInspector() {
    clearLocalDiff();
    renderAudio();
    if (!state.selected) {
      $("inspector-empty").classList.remove("hidden");
      $("inspector-content").classList.add("hidden");
      return;
    }
    $("inspector-empty").classList.add("hidden");
    $("inspector-content").classList.remove("hidden");

    const { kind, detail } = state.selected;
    const isReport = kind === "report";
    const cat = isReport ? reportType(detail) : "crash";

    const badges = el("div", "badge-row");
    badges.appendChild(el("span", `badge cat-${cat}`, CATEGORY_LABELS[cat] || cat));
    if (detail.ps5_model) badges.appendChild(el("span", "badge neutral", detail.ps5_model));
    if (detail.sim_fat_slim) badges.appendChild(el("span", "badge warn", "PS5 Fat/Slim Sim"));
    if (isReport && detail.evidence) {
      const e = detail.evidence;
      const status = !e.uploaded ? detail.status : e.partial ? "Uploaded · partial" : "Uploaded";
      badges.appendChild(el("span", e.partial ? "badge warn" : "badge neutral", status));
      if (e.symptom && e.symptom !== cat) badges.appendChild(el("span", "badge neutral", e.symptom));
      const count = e.diagnostics_only ? "No media attached" : e.paused_only ? "Paused frame" :
        `${e.native_frames}/${e.requested_frames} native`;
      badges.appendChild(el("span", "badge neutral", count));
      if (e.requested_payload !== "none") {
        const analysis = e.browser_pairs ? e.browser_pairs + " paired in browser" :
          e.replayed_frames + " replayed · " + e.compared_frames + " compared";
        badges.appendChild(el("span", "badge neutral", analysis));
      }
      if (e.reason) badges.appendChild(el("span", "badge warn", e.reason));
      if (detail.paused_relpath) {
        const link = el("a", "badge neutral", "Paused screenshot");
        link.href = mediaUrl(detail.paused_relpath);
        link.target = "_blank";
        link.rel = "noopener";
        badges.appendChild(link);
      }
    } else if (!isReport) {
      const known = detail.meta?.prior_session && detail.meta.context_status !== "orphaned";
      badges.appendChild(el("span", known ? "badge neutral" : "badge warn", crashContextLabel(detail)));
      if (detail.kind === "unclean_exit") {
        badges.appendChild(el("span", "badge neutral", "Interruption · no bundle"));
      }
    }
    if (detail.triage_status && detail.triage_status !== "none") {
      const label = detail.triage_status === "done" && detail.evidence?.partial ? "partial" : detail.triage_status;
      badges.appendChild(el("span", "badge neutral", `triage: ${label}`));
    }
    if (detail.vet_status) badges.appendChild(el("span", "badge good", `vet: ${detail.vet_status}`));
    if (detail.ai_ticket_id) badges.appendChild(el("span", "badge neutral", detail.ai_ticket_id));
    const controls = isReport && selectedInputs(detail);
    if (controls) badges.appendChild(el("span", "badge neutral", controls));
    $("insp-badges").replaceChildren(...badges.childNodes);

    $("insp-title").textContent = isReport
      ? (detail.title || `${CATEGORY_LABELS[cat] || cat} Report ${detail.id.slice(0, 8)}`)
      : (detail.title || `${detail.fault_kind} (${detail.cluster_id})`);

    const metaParts = [
      `id=${detail.id}`,
      `rev=${detail.git_rev || "-"}`,
      `tester=${detail.tester_name || "-"}`,
      `program=${detail.program_id || "-"}`,
      `at=${detail.created_at || "-"}`,
    ];
    if (!isReport) {
      metaParts.push(`cluster=${detail.cluster_id} (hits=${detail.cluster_hits || 1}, testers=${detail.cluster_unique_testers || 1})`);
    }
    $("insp-meta-line").textContent = metaParts.join("  |  ");
    renderLocation();
    syncField($("vet-hint-input"), detail.vet_hint || "");

    renderReportView();
  }

  // Clips are optional, short stereo PCM embedded in the report. Never send
  // the samples to a decoder service or create an audio context on selection.
  let player = null;
  function readClip(audio) {
    const c = audio?.clip;
    if (audio?.recorded !== true || c?.encoding !== "pcm_s16le" ||
        c.channels !== 2 || c.sample_rate !== 48000 ||
        !Number.isInteger(c.frames) || c.frames < 1 || c.frames > 240000 ||
        typeof c.data !== "string" || c.data.length !== 4 * Math.ceil(c.frames * 4 / 3)) return null;
    try {
      const raw = atob(c.data);
      if (raw.length !== c.frames * 4 || btoa(raw) !== c.data) return null;
      return new DataView(Uint8Array.from(raw, c => c.charCodeAt(0)).buffer);
    } catch {
      return null;
    }
  }

  function renderAudio() {
    const selected = state.selected;
    const report = selected?.kind === "report" ? selected.detail : null;
    const capture = report?.diagnostics?.capture, evidence = report?.evidence;
    const available = report?.category === "audio_input_softlock" &&
      (capture?.symptom ?? evidence?.symptom) === "audio" &&
      (evidence?.symptom ?? "audio") === "audio";
    $("audio-panel").classList.toggle("hidden", !available);
    const taggedAudio = available && [report.diagnostics, report.diagnostics?.audio, report.diagnostics?.audio?.clip]
      .every(part => !part || ((part.symptom === undefined || part.symptom === "audio") &&
          (part.diagnostics_only === undefined || part.diagnostics_only === false)));
    const audio = taggedAudio && (capture?.diagnostics_only === undefined || capture.diagnostics_only === false) &&
      !evidence?.diagnostics_only ? report.diagnostics?.audio : null;
    if (player && player.id === report?.id && audio?.recorded === true &&
        ["data", "encoding", "sample_rate", "channels", "frames"].every(k => audio.clip?.[k] === player.clip[k])) return;
    pauseAudio();
    player?.ctx?.close().catch(() => {});
    player = null;
    const samples = readClip(audio);
    $("audio-controls").classList.toggle("hidden", !samples);
    const frameId = s => typeof s === "string" && /^[1-9][0-9]{0,19}$/.test(s);
    const range = samples && audio.game_frames === 60 &&
      frameId(audio.first_present) && frameId(audio.last_present) &&
      BigInt(audio.last_present) - BigInt(audio.first_present) === 59n
        ? " · Frames " + audio.first_present + "–" + audio.last_present : "";
    $("audio-label").textContent = samples ? "Audio · 48 kHz stereo" + range :
      audio?.clip ? "No audio clip · Invalid recording" : "No audio clip";
    if (!samples) return;
    player = {id:report.id, clip:audio.clip, samples, position:0, source:null};
    $("audio-seek").max = String(audio.clip.frames);
    updateAudio();
  }

  function updateAudio() {
    if (!player) return;
    const p = player;
    if (p.source) {
      p.position = Math.min(p.clip.frames, Math.round((p.ctx.currentTime - p.start) * 48000));
      p.tick = requestAnimationFrame(updateAudio);
    }
    $("audio-play").textContent = p.source ? "Pause audio" : "Play audio";
    $("audio-play").classList.toggle("playing", !!p.source);
    $("audio-seek").value = String(p.position);
    const seconds = n => (n / 48000).toFixed(p.clip.frames < 480 ? 6 : 2);
    const time = seconds(p.position) + " / " + seconds(p.clip.frames) + " s";
    $("audio-time").textContent = time;
    $("audio-seek").setAttribute("aria-valuetext", time);
  }

  function pauseAudio() {
    if (!player?.source) return;
    cancelAnimationFrame(player.tick);
    player.source.onended = null;
    player.source.stop();
    player.source.disconnect();
    player.source = null;
    updateAudio();
  }

  async function playAudio() {
    const p = player;
    if (!p || p.source) return;
    let source;
    try {
      if (!p.ctx) {
        p.ctx = new AudioContext();
        p.buffer = p.ctx.createBuffer(2, p.clip.frames, 48000);
        for (let channel = 0; channel < 2; ++channel) {
          const out = p.buffer.getChannelData(channel);
          for (let i = 0; i < out.length; ++i)
            out[i] = p.samples.getInt16(i * 4 + channel * 2, true) / 32768;
        }
      }
      if (p.position >= p.clip.frames) p.position = 0;
      source = p.ctx.createBufferSource();
      source.buffer = p.buffer;
      source.connect(p.ctx.destination);
      source.onended = () => {
        if (player !== p || p.source !== source) return;
        p.position = p.clip.frames;
        pauseAudio();
      };
      p.start = p.ctx.currentTime - p.position / 48000;
      source.start(0, p.position / 48000);
      p.source = source;
      updateAudio();
      await p.ctx.resume();
    } catch {
      if (player !== p || (p.source && p.source !== source)) return;
      pauseAudio();
      showToast("Audio playback unavailable in this browser", true);
    }
  }

  function renderReportView() {
    const { kind, detail } = state.selected;
    const isReport = kind === "report";
    const burstCount = isReport ? inspectorFrames(detail).length : 0;
    if (!burstCount && state.detailTab === "capture") state.detailTab = "logs";
    const capture = state.detailTab === "capture";
    $("capture-tab").classList.toggle("hidden", !burstCount);
    $("visual-section").classList.toggle("hidden", !capture);
    $("detail-search-row").classList.toggle("hidden", capture);
    $("detail-output").classList.toggle("hidden", capture);
    document.querySelectorAll(".detail-tab").forEach((btn) => {
      const selected = btn.dataset.detail === state.detailTab;
      btn.classList.toggle("active", selected);
      btn.setAttribute("aria-pressed", String(selected));
    });
    if (capture) {
      $("seq-scrubber").max = String(Math.max(0, burstCount - 1));
      applySeqFrame(state.seqFrame);
      updateWipePercent($("wipe-range").value);
    } else {
      stopSeqPlayback();
      clearLocalDiff();
    }

    renderDetailOutput();
  }

  function renderDetailOutput() {
    if (!state.selected) return;
    const { kind, detail } = state.selected;
    const tab = state.detailTab === "capture" ? "logs" : state.detailTab;
    let text = "";

    if (tab === "logs") {
      if (kind === "report") {
        const diag = detail.diagnostics || {};
        const logTail = diag.log_tail || diag.klog_tail || "";
        text = [
          `Notes: ${detail.notes || "(none)"}`,
          "",
          logTail ? `--- klog / stderr tail ---\n${logTail}` : JSON.stringify(diag, omitClip, 2),
        ].join("\n");
      } else {
        text = [
          `Kind: ${detail.kind} | Fault: ${detail.fault_kind} @ ${detail.fault_addr}`,
          `Cluster: ${detail.cluster_id} (hits=${detail.cluster_hits}, unique_testers=${detail.cluster_unique_testers})`,
          JSON.stringify(detail.meta?.prior_session || "Prior session unavailable", null, 2),
          detail.log_tail
            ? (detail.kind === "mcrash" && detail.meta?.prior_session
                ? "--- Crash log tail ---"
                : "--- Legacy log · origin unverified ---")
            : "",
          detail.log_tail || "",
        ].join("\n");
      }
    } else if (tab === "profiler") {
      if (kind === "report") {
        text = JSON.stringify(detail.diagnostics || {}, omitClip, 2);
      } else {
        text = JSON.stringify(detail.meta || {}, null, 2);
      }
    } else if (tab === "vuid") {
      if (kind === "report") {
        const tr = detail.triage || {};
        text = [
          detail.triage_error ? `TRIAGE ERROR:\n${detail.triage_error}\n` : "",
          JSON.stringify(tr.comparisons || tr.pixel_diff || {}, null, 2),
          "",
          JSON.stringify(tr.replay || {}, null, 2),
          "",
          tr.stdout_tail || "",
        ].filter(Boolean).join("\n");
      } else {
        text = detail.triage_error || "Select Crash clusters for the crash analysis.";
      }
    } else if (tab === "crash") {
      if (kind === "crash") {
        text = [
          detail.triage_error ? `TRIAGE ERROR:\n${detail.triage_error}\n` : "",
          JSON.stringify(detail.triage || {}, null, 2),
        ].filter(Boolean).join("\n");
      } else {
        text = JSON.stringify(state.clusters, null, 2);
      }
    }

    const q = $("detail-filter").value.trim().toLowerCase();
    if (q) {
      const filtered = text.split("\n").filter((ln) => ln.toLowerCase().includes(q));
      text = filtered.length ? filtered.join("\n") : `(No lines matching "${q}")`;
    }
    $("detail-output").textContent = text;
  }

  async function submitVet(action) {
    if (!state.selected) return;
    const { kind, id } = state.selected;
    const hint = $("vet-hint-input").value.trim();
    const targetId = $("merge-target-input").value.trim();
    try {
      const res = await apiFetch(`/admin/api/items/${kind}/${id}/vet`, {
        method: "POST",
        body: { action, hint, target_id: targetId },
      });
      showToast(`Updated ${kind} (${action}${res.ai_ticket_id ? ` -> ${res.ai_ticket_id}` : ""})`);
      await loadFeed();
    } catch (err) {
      showToast(`Vet failed: ${err.message}`, true);
    }
  }

  // ------------------------------------------------------------------
  // AI Fix Queue Tab
  // ------------------------------------------------------------------
  async function loadAiQueue() {
    const status = $("ai-status-filter").value;
    const url = status ? `/admin/api/ai-queue?status=${encodeURIComponent(status)}` : "/admin/api/ai-queue";
    const data = await apiFetch(url);
    state.aiTickets = data.tickets || [];
    if (!state.aiTickets.some((t) => t.ticket_id === state.selectedTicket?.ticket.ticket_id)) {
      state.selectedTicket = null;
      $("ai-preview-empty").classList.remove("hidden");
      $("ai-preview-body").classList.add("hidden");
    }
    renderAiTicketList();
  }

  function renderAiTicketList() {
    const container = $("ai-ticket-list");
    if (!state.aiTickets.length) {
      emptyList(container, "No tickets here", "Choose another status or vet a report from the live feed.");
      return;
    }
    const frag = document.createDocumentFragment();
    for (const t of state.aiTickets) {
      const card = el("button", "feed-card");
      card.type = "button";
      if (state.selectedTicket && state.selectedTicket.ticket.ticket_id === t.ticket_id) {
        card.classList.add("selected");
      }
      card.setAttribute("aria-pressed", String(card.classList.contains("selected")));
      card.addEventListener("click", () => selectAiTicket(t));

      const top = el("span", "feed-card-top");
      const badges = el("span", "badge-row");
      badges.appendChild(el("span", "badge neutral", t.ticket_id));
      badges.appendChild(el("span", `badge cat-${t.category}`, CATEGORY_LABELS[t.category] || t.category));
      badges.appendChild(el("span", "badge warn", `Priority ${t.priority}`));
      if ((t.cluster_hits || 1) > 1) {
        badges.appendChild(el("span", "badge bad", `${t.cluster_hits}x`));
      }
      top.appendChild(badges);
      top.appendChild(el("span", "badge good", t.status.replaceAll("_", " ")));

      const title = el("span", "feed-card-title", t.dev_hint || `${t.source_kind}:${t.source_id}`);
      const meta = el("span", "feed-card-meta");
      meta.appendChild(el("span", "mono", t.git_rev || "no-rev"));
      meta.appendChild(el("span", "", t.ps5_model || "-"));
      if (t.fixed_in_rev) meta.appendChild(el("span", "mono", `fixed=${t.fixed_in_rev}`));

      card.append(top, title, meta);
      frag.appendChild(card);
    }
    container.replaceChildren(frag);
  }

  function omitClip(key, value) {
    return key === "clip" ? "[Audio omitted]" : value;
  }

  async function selectAiTicket(ticket) {
    const data = await apiFetch(`/admin/api/ai-queue/${encodeURIComponent(ticket.ticket_id)}/export`);
    // Older exports include even the truncated PCM in their fenced diagnostics.
    const audio = data.bundle?.untrusted_metadata_fenced?.data?.diagnostics?.audio;
    if (audio && Object.hasOwn(audio, "clip")) {
      const encoded = audio.clip?.data;
      audio.clip = "[Audio omitted]";
      if (typeof encoded === "string" && encoded)
        data.markdown = data.markdown.replaceAll(JSON.stringify(encoded), JSON.stringify(audio.clip));
    }
    state.selectedTicket = { ticket, bundle: data.bundle, markdown: data.markdown };
    $("ai-preview-empty").classList.add("hidden");
    $("ai-preview-body").classList.remove("hidden");
    $("ai-preview-title").textContent = `${ticket.ticket_id} — ${CATEGORY_LABELS[ticket.category] || ticket.category}`;
    $("ai-fixed-rev").value = ticket.fixed_in_rev || "";
    $("ai-preview-text").textContent = data.markdown;
    highlightCard($("ai-ticket-list"), state.aiTickets.indexOf(ticket), $("ai-preview-body"));
  }

  async function markSelectedTicketFixed() {
    if (!state.selectedTicket) return;
    const rev = $("ai-fixed-rev").value.trim();
    if (!rev) {
      showToast("Enter the git_rev that fixed this ticket", true);
      return;
    }
    const tid = state.selectedTicket.ticket.ticket_id;
    await apiFetch(`/admin/api/ai-queue/${encodeURIComponent(tid)}/status`, {
      method: "POST",
      body: { status: "fixed", fixed_in_rev: rev },
    });
    showToast(`Marked ${tid} fixed in ${rev}`);
    if (!state.wsConnected) await Promise.all([loadFeed(), loadAiQueue(), loadProcessed({ preserveSelection: true })]);
  }

  // ------------------------------------------------------------------
  // Processed Tab (Re-Replay Verification & Golden Bank Promotion)
  // ------------------------------------------------------------------
  function processedStatusInfo(ticket) {
    if (ticket.golden_id) {
      return { label: "Banked", cls: "proc-pill-banked" };
    }
    if (ticket.archived_at) {
      return { label: "Archived", cls: "proc-pill-archived" };
    }
    switch (ticket.verified_status) {
      case "queued":
        return { label: "Queued", cls: "proc-pill-running" };
      case "running":
        return { label: "Running", cls: "proc-pill-running" };
      case "passed":
        return { label: "Verified PASS", cls: "proc-pill-pass" };
      case "failed":
        return { label: "Verified FAIL", cls: "proc-pill-fail" };
      default:
        return { label: "Not verified", cls: "neutral" };
    }
  }

  function formatMetricNumber(val, digits = 3) {
    if (val === null || val === undefined || !Number.isFinite(Number(val))) return null;
    const n = Number(val);
    if (Number.isInteger(n)) return String(n);
    return Number(n.toFixed(digits)).toString();
  }

  function stopProcessedSeqPlayback() {
    if (state.procSeqTimer !== null) {
      window.clearInterval(state.procSeqTimer);
      state.procSeqTimer = null;
    }
    const btn = $("proc-seq-play-btn");
    if (btn) btn.textContent = "Play";
  }

  function updateProcessedWipePercent(pct) {
    const clamped = Math.max(0, Math.min(100, Number(pct) || 0));
    $("proc-wipe-range").value = String(clamped);
    $("proc-wipe-frame").style.setProperty("--split", `${clamped}%`);
  }

  async function loadProcessed({ preserveSelection = true } = {}) {
    const req = ++state.processedRequest;
    const filter = $("processed-filter").value || "unbanked";
    const data = await apiFetch(`/admin/api/processed?filter=${encodeURIComponent(filter)}`, { cache: "no-store" });
    if (req !== state.processedRequest) return;
    if (data.summary) updateSummaryBar(data.summary);
    state.processedTickets = data.tickets || [];
    $("processed-count").textContent = String(state.processedTickets.length);
    renderProcessedList();

    if (preserveSelection && state.selectedProcessed) {
      const currentId = state.selectedProcessed.ticket_id;
      const inList = state.processedTickets.some((t) => t.ticket_id === currentId);
      if (inList) {
        await selectProcessedTicket(currentId, { keepView: true });
      } else if (!state.selectedProcessed.golden_id && !state.selectedProcessed.archived_at) {
        state.selectedProcessed = null;
        stopProcessedSeqPlayback();
        renderProcessedInspector();
      }
    }
  }

  function renderProcessedList() {
    const container = $("processed-list");
    const items = state.processedTickets || [];
    if (!items.length) {
      const filter = $("processed-filter").value || "unbanked";
      const emptyMsg = filter === "unbanked"
        ? "All fixed tickets have been promoted to Golden Bank or archived."
        : "No fixed tickets match this filter.";
      emptyList(container, "No processed tickets", emptyMsg);
      return;
    }

    const frag = document.createDocumentFragment();
    for (const t of items) {
      const card = el("button", "feed-card");
      card.type = "button";
      card.dataset.ticketId = t.ticket_id;
      const isSelected = state.selectedProcessed && state.selectedProcessed.ticket_id === t.ticket_id;
      if (isSelected) card.classList.add("selected");
      card.setAttribute("aria-pressed", String(Boolean(isSelected)));
      card.addEventListener("click", () => {
        selectProcessedTicket(t.ticket_id, { keepView: false }).catch(() => showToast("Couldn’t load ticket details.", true));
      });

      const top = el("span", "feed-card-top");
      const badges = el("span", "badge-row");
      badges.appendChild(el("span", "badge neutral mono", t.ticket_id));
      badges.appendChild(el("span", `badge cat-${t.category}`, CATEGORY_LABELS[t.category] || t.category));
      top.appendChild(badges);

      const st = processedStatusInfo(t);
      top.appendChild(el("span", `badge ${st.cls}`, st.label));

      const titleEl = el("span", "feed-card-title", t.title || t.dev_hint || `${t.source_kind}:${t.source_id}`);

      const meta = el("span", "feed-card-meta");
      if (t.fixed_in_rev) meta.appendChild(el("span", "mono", `fixed=${t.fixed_in_rev}`));
      else meta.appendChild(el("span", "mono", t.git_rev || "no-rev"));

      const oldMae = formatMetricNumber(t.old_metrics?.mae, 3);
      const newMae = formatMetricNumber(t.verified_metrics?.mae, 3);
      if (oldMae !== null && newMae !== null) {
        const improved = Number(t.verified_metrics.mae) <= Number(t.old_metrics.mae);
        meta.appendChild(el("span", `badge mono ${improved ? "good" : "warn"}`, `MAE ${oldMae} → ${newMae}`));
      } else if (newMae !== null) {
        meta.appendChild(el("span", "badge mono neutral", `MAE ${newMae}`));
      } else if (oldMae !== null) {
        meta.appendChild(el("span", "mono", `old MAE ${oldMae}`));
      }

      const age = el("time", "", formatRelativeAge(t.updated_at));
      age.title = (t.updated_at || "").replace("T", " ").replace("Z", " UTC");
      meta.appendChild(age);

      card.append(top, titleEl, meta);
      frag.appendChild(card);
    }
    container.replaceChildren(frag);
  }

  async function selectProcessedTicket(ticketId, { keepView = false } = {}) {
    const req = ++state.processedDetailRequest;
    const isNewTicket = !state.selectedProcessed || state.selectedProcessed.ticket_id !== ticketId;
    if (!keepView || isNewTicket) stopProcessedSeqPlayback();

    const data = await apiFetch(`/admin/api/processed/${encodeURIComponent(ticketId)}`, { cache: "no-store" });
    if (req !== state.processedDetailRequest) return;
    const detail = data.ticket;
    state.selectedProcessed = detail;

    if (isNewTicket) {
      state.procSeqFrame = 0;
      const hasNew = Array.isArray(detail.frames) && detail.frames.some((f) => Boolean(f.new_replay_url));
      state.procPair = hasNew ? "ps5-new" : "ps5-old";
      state.procViewMode = "wipe";
      updateProcessedWipePercent(50);
    } else if (Array.isArray(detail.frames) && state.procSeqFrame >= detail.frames.length) {
      state.procSeqFrame = Math.max(0, detail.frames.length - 1);
    }

    renderProcessedInspector();
    const idx = state.processedTickets.findIndex((t) => t.ticket_id === ticketId);
    if (!keepView && idx >= 0) {
      highlightCard($("processed-list"), idx, $("processed-content"));
    } else {
      renderProcessedList();
    }
  }

  function processedPairConfig(frame, pair, isHost) {
    const ps5Label = isHost ? "Host Capture" : "PS5 Capture";
    if (pair === "ps5-old") {
      return {
        leftLabel: ps5Label,
        rightLabel: "Old (broken) Replay",
        leftUrl: frame.ps5_url || "",
        rightUrl: frame.old_replay_url || "",
        diffUrl: frame.old_diff_url || "",
        metrics: frame.old_metrics || {},
        missingHint: !frame.old_replay_url ? "Original triage replay image is unavailable for this frame." : "",
      };
    }
    if (pair === "old-new") {
      return {
        leftLabel: "Old (broken) Replay",
        rightLabel: "New (verified) Replay",
        leftUrl: frame.old_replay_url || "",
        rightUrl: frame.new_replay_url || "",
        diffUrl: frame.old_vs_new_diff_url || "",
        metrics: frame.old_vs_new_metrics || {},
        missingHint: !frame.new_replay_url
          ? "Click Re-run replay above to generate a new verified Linux GPU-1 replay."
          : !frame.old_replay_url
            ? "Original triage replay image is unavailable to compare against."
            : "",
      };
    }
    return {
      leftLabel: ps5Label,
      rightLabel: "New (verified) Replay",
      leftUrl: frame.ps5_url || "",
      rightUrl: frame.new_replay_url || "",
      diffUrl: frame.new_diff_url || "",
      metrics: frame.new_metrics || {},
      missingHint: !frame.new_replay_url
        ? "No verified replay yet — click Re-run replay above, or switch to PS5 vs Old replay."
        : "",
    };
  }

  function applyProcessedVisualState() {
    const t = state.selectedProcessed;
    const section = $("proc-visual-section");
    if (!t || !Array.isArray(t.frames) || !t.frames.length) {
      section.classList.add("hidden");
      stopProcessedSeqPlayback();
      return;
    }
    section.classList.remove("hidden");

    const frames = t.frames;
    const fidx = Math.max(0, Math.min(state.procSeqFrame, frames.length - 1));
    state.procSeqFrame = fidx;
    const frame = frames[fidx];
    const isHost = t.ps5_model === "Host";

    document.querySelectorAll(".proc-pair-btn").forEach((btn) => {
      const active = btn.dataset.procPair === state.procPair;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    });

    const seqControls = $("proc-seq-controls");
    const hasSeq = frames.length > 1;
    seqControls.classList.toggle("hidden", !hasSeq);
    $("proc-seq-scrubber").max = String(Math.max(0, frames.length - 1));
    $("proc-seq-scrubber").value = String(fidx);
    $("proc-seq-frame-label").textContent = [
      hasSeq ? `${fidx + 1} / ${frames.length}` : "",
      frame.id ? `Frame ${frame.id}` : "",
    ].filter(Boolean).join(" · ") || "Frame 1";
    if (!hasSeq) stopProcessedSeqPlayback();

    const cfg = processedPairConfig(frame, state.procPair, isHost);
    const paired = Boolean(cfg.leftUrl && cfg.rightUrl);
    const hasAny = Boolean(cfg.leftUrl || cfg.rightUrl);
    const hasDiff = Boolean(cfg.diffUrl);

    let mode = state.procViewMode;
    if (mode === "wipe" && !paired) mode = hasAny ? "side" : (hasDiff ? "diff" : "side");
    if (mode === "diff" && !hasDiff) mode = paired ? "wipe" : "side";

    document.querySelectorAll(".proc-mode-btn").forEach((btn) => {
      const v = btn.dataset.procView;
      const avail = v === "wipe" ? paired : v === "diff" ? hasDiff : hasAny;
      btn.classList.toggle("active", v === mode);
      btn.classList.toggle("hidden", !avail);
      btn.setAttribute("aria-pressed", String(v === mode));
    });

    const hintEl = $("proc-visual-hint");
    hintEl.textContent = cfg.missingHint || "";
    hintEl.classList.toggle("hidden", !cfg.missingHint);

    $("proc-wipe-label-left").textContent = cfg.leftLabel;
    $("proc-wipe-label-right").textContent = cfg.rightLabel;
    $("proc-side-label-left").textContent = cfg.leftLabel;
    $("proc-side-label-right").textContent = cfg.rightLabel;
    $("proc-wipe-img-top").alt = cfg.leftLabel;
    $("proc-wipe-img-base").alt = cfg.rightLabel;
    $("proc-side-img-left").alt = cfg.leftLabel;
    $("proc-side-img-right").alt = cfg.rightLabel;
    $("proc-side-card-left").classList.toggle("hidden", !cfg.leftUrl);
    $("proc-side-card-right").classList.toggle("hidden", !cfg.rightUrl);

    for (const [id, url] of [
      ["proc-wipe-img-top", cfg.leftUrl],
      ["proc-side-img-left", cfg.leftUrl],
      ["proc-wipe-img-base", cfg.rightUrl],
      ["proc-side-img-right", cfg.rightUrl],
      ["proc-diff-img", cfg.diffUrl],
    ]) {
      const img = $(id);
      if (!url) img.removeAttribute("src");
      else if (img.getAttribute("src") !== url) img.src = url;
    }

    $("proc-diff-caption").textContent = `${cfg.leftLabel} vs ${cfg.rightLabel} · Pixel difference 4×`;
    $("proc-view-wipe").classList.toggle("hidden", mode !== "wipe" || !paired);
    $("proc-view-side").classList.toggle("hidden", mode !== "side" || !hasAny);
    $("proc-view-diff").classList.toggle("hidden", mode !== "diff" || !hasDiff);
    if (mode === "wipe" && paired) {
      updateProcessedWipePercent($("proc-wipe-range").value);
    }

    const fm = cfg.metrics || {};
    const pills = [];
    for (const [name, val, suffix] of [
      ["Frame MAE", formatMetricNumber(fm.mae, 4), ""],
      ["Max diff", formatMetricNumber(fm.max_channel_diff, 0), ""],
      ["Diff %", formatMetricNumber(fm.diff_pct, 4), "%"],
      ["PSNR", formatMetricNumber(fm.psnr_db, 2), " dB"],
    ]) {
      if (val !== null) pills.push(el("span", "metric-pill", `${name}: ${val}${suffix}`));
    }
    $("proc-frame-metrics-strip").replaceChildren(...pills);
  }

  function renderProcessedMetricsBar(t) {
    const oldM = t.old_metrics || {};
    const newM = t.verified_metrics || {};
    const hasNew = t.verified_status === "passed" || t.verified_status === "failed";
    const pills = [];

    const addDelta = (label, oldVal, newVal, suffix = "", digits = 3, lowerBetter = true) => {
      const o = formatMetricNumber(oldVal, digits);
      const n = formatMetricNumber(newVal, digits);
      if (o === null && n === null) return;
      let cls = "metric-pill";
      let text = "";
      if (o !== null && n !== null) {
        text = `${label}: ${o}${suffix} → ${n}${suffix}`;
        if (lowerBetter) {
          cls += Number(newVal) <= Number(oldVal) ? " good" : " warn";
        }
      } else if (n !== null) {
        text = `${label}: ${n}${suffix}`;
      } else {
        text = `${label} (old): ${o}${suffix}`;
      }
      pills.push(el("span", cls, text));
    };

    addDelta("MAE", oldM.mae, hasNew ? newM.mae : null, "", 4, true);
    addDelta("Max diff", oldM.max_channel_diff, hasNew ? newM.max_channel_diff : null, "", 0, true);
    addDelta("Diff %", oldM.diff_pct, hasNew ? newM.diff_pct : null, "%", 4, true);

    if (hasNew && newM.vuid_errors !== undefined && newM.vuid_errors !== null) {
      const v = Number(newM.vuid_errors);
      const oldV = oldM.vuid_errors;
      const suffix = oldV !== undefined && oldV !== null && Number(oldV) !== v ? ` (was ${oldV})` : "";
      pills.push(el("span", `metric-pill ${v === 0 ? "good" : "bad"}`, `VUIDs: ${v}${suffix}`));
    } else if (oldM.vuid_errors !== undefined && oldM.vuid_errors !== null) {
      pills.push(el("span", `metric-pill ${Number(oldM.vuid_errors) === 0 ? "neutral" : "bad"}`, `VUIDs (old): ${oldM.vuid_errors}`));
    }

    if (hasNew && newM.nan_count !== undefined && newM.nan_count !== null) {
      const n = Number(newM.nan_count);
      const oldN = oldM.nan_count;
      const suffix = oldN !== undefined && oldN !== null && Number(oldN) !== n ? ` (was ${oldN})` : "";
      pills.push(el("span", `metric-pill ${n === 0 ? "good" : "bad"}`, `NaNs: ${n}${suffix}`));
    } else if (oldM.nan_count !== undefined && oldM.nan_count !== null) {
      pills.push(el("span", `metric-pill ${Number(oldM.nan_count) === 0 ? "neutral" : "bad"}`, `NaNs (old): ${oldM.nan_count}`));
    }

    addDelta("tMAE", oldM.tmae, hasNew ? newM.tmae : null, "", 4, true);
    addDelta("alt_px", oldM.alt_px, hasNew ? newM.alt_px : null, "", 0, true);
    addDelta("luma_range", oldM.luma_range, hasNew ? newM.luma_range : null, "", 4, true);

    if (t.fixed_in_rev) {
      pills.push(el("span", "metric-pill", `fixed_in_rev: ${t.fixed_in_rev}`));
    }
    if (t.verified_rev) {
      pills.push(el("span", "metric-pill", `verified_rev: ${t.verified_rev}`));
    }
    $("proc-metrics-bar").replaceChildren(...pills);
  }

  function renderProcessedInspector() {
    const t = state.selectedProcessed;
    if (!t) {
      $("processed-empty").classList.remove("hidden");
      $("processed-content").classList.add("hidden");
      return;
    }
    $("processed-empty").classList.add("hidden");
    $("processed-content").classList.remove("hidden");

    const running = t.verified_status === "queued" || t.verified_status === "running";
    const reverifyBtn = $("btn-proc-reverify");
    reverifyBtn.disabled = running || !t.can_reverify;
    reverifyBtn.querySelector("span").textContent = running
      ? (t.verified_status === "queued" ? "Queued…" : "Re-replaying…")
      : "Re-run replay";
    reverifyBtn.title = running
      ? "Linux GPU-1 verification is in progress"
      : t.can_reverify
        ? "Run fresh Linux GPU-1 replay with Khronos validation"
        : "No replayable .mframe/.mseq capture attached to this ticket";

    const promoteBtn = $("btn-proc-promote");
    promoteBtn.disabled = !t.can_promote || running;
    if (t.golden_id) {
      promoteBtn.title = `Already banked as ${t.golden_id}`;
    } else if (running) {
      promoteBtn.title = "Wait for verification to complete";
    } else if (t.verified_status !== "passed") {
      promoteBtn.title = "Run Linux GPU-1 replay verification and pass with 0 VUIDs and 0 NaNs before promoting";
    } else if (!t.can_promote) {
      promoteBtn.title = "Requires verified PASS with 0 VUIDs, 0 NaNs, and complete PS5 capture";
    } else {
      promoteBtn.title = "Promote verified clean capture to Golden Bank";
    }

    const archiveBtn = $("btn-proc-archive");
    archiveBtn.disabled = running || Boolean(t.golden_id);
    archiveBtn.title = t.golden_id
      ? "Already banked in Golden Bank"
      : "Archive this fixed ticket without adding it to Golden Bank";

    const liveStatus = $("proc-reverify-status");
    if (t.verified_status === "queued") {
      liveStatus.textContent = "Queued for Linux GPU-1 verification…";
    } else if (t.verified_status === "running") {
      liveStatus.textContent = "Running Linux GPU-1 replay with Khronos validation…";
    } else if (t.verified_at) {
      liveStatus.textContent = `Last verified ${formatRelativeAge(t.verified_at)}${t.verified_rev ? ` on ${t.verified_rev}` : ""}`;
    } else {
      liveStatus.textContent = t.can_reverify ? "Not yet verified on current build." : "No capture payload to re-replay.";
    }

    const bankedBanner = $("proc-banked-banner");
    if (t.golden_id) {
      bankedBanner.classList.remove("hidden");
      bankedBanner.replaceChildren(
        el("span", "badge proc-pill-banked", "Banked"),
        el("code", "mono", t.golden_id),
        el("span", "muted", t.promoted_at ? `Promoted ${t.promoted_at.replace("T", " ").replace("Z", " UTC")}` : ""),
      );
    } else {
      bankedBanner.classList.add("hidden");
      bankedBanner.replaceChildren();
    }

    const archivedBanner = $("proc-archived-banner");
    if (t.archived_at && !t.golden_id) {
      archivedBanner.classList.remove("hidden");
      const parts = [
        el("span", "badge proc-pill-archived", "Archived"),
        el("span", "muted", `Archived ${t.archived_at.replace("T", " ").replace("Z", " UTC")}`),
      ];
      if (t.archive_note) parts.push(el("span", "", `· ${t.archive_note}`));
      archivedBanner.replaceChildren(...parts);
    } else {
      archivedBanner.classList.add("hidden");
      archivedBanner.replaceChildren();
    }

    const badges = [];
    badges.push(el("span", "badge neutral mono", t.ticket_id));
    badges.push(el("span", `badge cat-${t.category}`, CATEGORY_LABELS[t.category] || t.category));
    const st = processedStatusInfo(t);
    badges.push(el("span", `badge ${st.cls}`, st.label));
    if (t.fixed_in_rev) badges.push(el("span", "badge neutral mono", `fixed: ${t.fixed_in_rev}`));
    if (t.verified_rev) badges.push(el("span", "badge neutral mono", `verified: ${t.verified_rev}`));
    if (t.sim_fat_slim) badges.push(el("span", "badge warn", "PS5 Fat/Slim Sim"));
    else if (t.ps5_model) badges.push(el("span", "badge neutral", t.ps5_model));
    $("proc-badges").replaceChildren(...badges);

    $("proc-title").textContent = t.title || `${t.ticket_id} — ${CATEGORY_LABELS[t.category] || t.category}`;
    const metaParts = [
      `source=${t.source_kind}:${t.source_id}`,
      `orig_rev=${t.git_rev || "-"}`,
      `tester=${t.tester_name || "-"}`,
      `payload=${t.payload_type || "none"}`,
      `updated=${t.updated_at || "-"}`,
    ];
    $("proc-meta-line").textContent = metaParts.join("  |  ");

    const errBanner = $("proc-error-banner");
    if (t.verified_error) {
      errBanner.textContent = `Verification error: ${t.verified_error}`;
      errBanner.classList.remove("hidden");
    } else {
      errBanner.textContent = "";
      errBanner.classList.add("hidden");
    }

    renderProcessedMetricsBar(t);
    applyProcessedVisualState();

    const detailLines = [
      `Ticket: ${t.ticket_id} (${t.status})`,
      `Developer hint: ${t.dev_hint || "(none)"}`,
      t.archive_note ? `Archive note: ${t.archive_note}` : "",
      t.source_report?.notes ? `Tester notes: ${t.source_report.notes}` : "",
      t.source_crash ? `Crash: ${t.source_crash.fault_kind} @ ${t.source_crash.fault_addr} (cluster ${t.source_crash.cluster_id})` : "",
      t.verified_metrics?.stdout_tail ? `\n--- Verified replay log tail ---\n${t.verified_metrics.stdout_tail}` : "",
    ].filter(Boolean);
    $("proc-detail-output").textContent = detailLines.join("\n");
  }

  async function triggerProcessedReverify() {
    const t = state.selectedProcessed;
    if (!t) return;
    const btn = $("btn-proc-reverify");
    btn.disabled = true;
    try {
      await apiFetch(`/admin/api/processed/${encodeURIComponent(t.ticket_id)}/reverify`, { method: "POST" });
      showToast(`Queued Linux GPU-1 re-replay for ${t.ticket_id}`);
      await loadProcessed({ preserveSelection: true });
    } catch (err) {
      showToast(`Re-replay failed: ${err.message}`, true);
      await loadProcessed({ preserveSelection: true }).catch(() => {});
    }
  }

  function updatePromoteSubmitState() {
    const gid = $("promote-golden-id").value.trim();
    const checked = $("promote-confirm-check").checked;
    $("promote-confirm").disabled = !(checked && /^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/.test(gid) && !gid.includes(".."));
  }

  function openPromoteGoldenDialog() {
    const t = state.selectedProcessed;
    if (!t || !t.can_promote) return;
    stopProcessedSeqPlayback();
    $("promote-ticket-summary").textContent =
      `${t.ticket_id} · fixed=${t.fixed_in_rev || "-"} · verified=${t.verified_rev || "-"} · VUIDs=${t.verified_metrics?.vuid_errors ?? "?"} · NaNs=${t.verified_metrics?.nan_count ?? "?"}`;
    $("promote-golden-id").value = t.suggested_golden_id || "";
    $("promote-tags").value = t.category ? `${t.category},regression` : "regression";
    $("promote-confirm-check").checked = false;
    $("promote-error").textContent = "";
    $("promote-error").classList.add("hidden");
    updatePromoteSubmitState();
    $("promote-golden-dialog").showModal();
    $("promote-golden-id").focus();
  }

  async function submitPromoteGolden(event) {
    event.preventDefault();
    const t = state.selectedProcessed;
    if (!t) return;
    const goldenId = $("promote-golden-id").value.trim();
    const tagsRaw = $("promote-tags").value.trim();
    const confirmVisual = $("promote-confirm-check").checked;
    const confirmBtn = $("promote-confirm");
    confirmBtn.disabled = true;
    $("promote-error").classList.add("hidden");
    try {
      const res = await apiFetch(`/admin/api/processed/${encodeURIComponent(t.ticket_id)}/promote-golden`, {
        method: "POST",
        body: { golden_id: goldenId, tags: tagsRaw, confirm_visual: confirmVisual },
      });
      $("promote-golden-dialog").close();
      if (res.summary) updateSummaryBar(res.summary);
      if (res.ticket) {
        state.selectedProcessed = res.ticket;
        renderProcessedInspector();
      }
      showToast(`Promoted ${t.ticket_id} to Golden Bank as ${res.golden_id}`);
      await loadProcessed({ preserveSelection: true });
    } catch (err) {
      $("promote-error").textContent = err.message;
      $("promote-error").classList.remove("hidden");
      updatePromoteSubmitState();
    }
  }

  function openArchiveProcessedDialog() {
    const t = state.selectedProcessed;
    if (!t) return;
    stopProcessedSeqPlayback();
    $("archive-ticket-summary").textContent = `${t.ticket_id} · ${t.title || t.category}`;
    $("archive-note-input").value = t.archive_note || "";
    $("archive-error").textContent = "";
    $("archive-error").classList.add("hidden");
    $("archive-confirm").disabled = false;
    $("archive-processed-dialog").showModal();
    $("archive-note-input").focus();
  }

  async function submitArchiveProcessed(event) {
    event.preventDefault();
    const t = state.selectedProcessed;
    if (!t) return;
    const note = $("archive-note-input").value.trim();
    const btn = $("archive-confirm");
    btn.disabled = true;
    $("archive-error").classList.add("hidden");
    try {
      const res = await apiFetch(`/admin/api/processed/${encodeURIComponent(t.ticket_id)}/archive`, {
        method: "POST",
        body: { note },
      });
      $("archive-processed-dialog").close();
      if (res.summary) updateSummaryBar(res.summary);
      if (res.ticket) {
        state.selectedProcessed = res.ticket;
        renderProcessedInspector();
      }
      showToast(`Archived ${t.ticket_id} as fixed`);
      await loadProcessed({ preserveSelection: true });
    } catch (err) {
      $("archive-error").textContent = err.message;
      $("archive-error").classList.remove("hidden");
      btn.disabled = false;
    }
  }

  // ------------------------------------------------------------------
  // Tester Keys & Build Gate Tab
  // ------------------------------------------------------------------
  // A live heartbeat by itself is not a play clock. Older hubs can give
  // retained counts, but never infer hours from sign-in or report dates.
  let stats = {request: 0, rows: [], note: "", loading: false, last: 0};
  async function loadStatistics() {
    const request = ++stats.request;
    stats.loading = true;
    $("stats-refresh").disabled = true;
    try {
      const roster = await apiFetch("/admin/api/testers");
      let rows, note = "";
      if (roster.statistics_available) {
        rows = (await apiFetch("/admin/api/statistics")).testers;
      } else {
        const feed = await apiFetch("/admin/api/feed?limit=500");
        const counts = new Map();
        rows = roster.testers.map(t => {
          const r = {id:t.id, name:t.name, revoked:t.revoked, active_ms:null,
                     reports_total:0, crashes_total:0, interruptions_total:0};
          counts.set(t.id, r);
          return r;
        });
        for (const r of feed.reports) {
          if (r.completed_at && counts.has(r.tester_id)) counts.get(r.tester_id).reports_total++;
        }
        for (const c of feed.crashes) {
          const r = counts.get(c.tester_id);
          if (r && c.kind === "unclean_exit") ++r.interruptions_total;
          if (r && c.kind === "mcrash") ++r.crashes_total;
        }
        const clipped = feed.reports.length < feed.summary.reports_total ||
                        feed.crashes.length < feed.summary.crashes_total;
        note = (clipped ? "Only the latest 500 reports and 500 crashes are included." :
          "Showing completed reports still on disk.") + " Playtime needs the updated hub and tester build.";
      }
      if (request !== stats.request) return;
      const accounts = new Map(roster.testers.map(t => [t.id, t]));
      stats.rows = rows.map(r => {
        const t = accounts.get(r.id);
        const tracked = !!r.tracking_since && Number.isSafeInteger(r.active_ms);
        const eligible = tracked && !r.tracking_limited && r.active_ms > 0;
        return {...r, tracked, short:t?.short_id || r.id.slice(0, 8),
          rate:eligible ? r.reports * 3600000 / r.active_ms : null,
          timePer:eligible && r.reports ? r.active_ms / r.reports : null};
      });
      stats.note = note;
      stats.last = Date.now();
      renderStatistics();
    } catch {
      if (request === stats.request)
        $("stats-status").textContent = "Couldn’t refresh statistics. The figures may be out of date.";
    } finally {
      if (request === stats.request) {
        stats.loading = false;
        $("stats-refresh").disabled = false;
      }
    }
  }

  function playDuration(ms) {
    if (ms == null) return "—";
    if (ms < 1000) return ms > 0 ? "<1s" : "0m";
    const seconds = Math.floor(ms / 1000), minutes = Math.floor(seconds / 60);
    if (!minutes) return seconds + "s";
    if (minutes < 60) return minutes + "m" + (seconds % 60 ? " " + seconds % 60 + "s" : "");
    return Math.floor(minutes / 60) + "h " + String(minutes % 60).padStart(2, "0") + "m";
  }

  function rateText(x) {
    if (x == null) return "—";
    if (x > 0 && x < .01) return "<0.01";
    return x.toLocaleString(undefined, {maximumFractionDigits:2});
  }

  function renderStatistics() {
    const needle = $("stats-search").value.toLocaleLowerCase().trim();
    const filter = $("stats-filter").value, sort = $("stats-sort").value;
    const rows = stats.rows.filter(t => {
      if (![t.name, beautifyTesterName(t.name), t.short, t.id].some(s => s.toLocaleLowerCase().includes(needle))) return false;
      switch (filter) {
        case "active": return !t.revoked;
        case "played": return t.active_ms > 0;
        case "none": return t.rate === 0;
        case "waiting": return !t.tracked;
        case "revoked": return t.revoked;
        default: return true;
      }
    });
    rows.sort((a, b) => {
      const name = a.name.localeCompare(b.name) || a.id.localeCompare(b.id);
      if (sort === "name") return name;
      if (sort === "reports") return b.reports_total - a.reports_total || name;
      const time = (b.active_ms ?? -1) - (a.active_ms ?? -1);
      if (sort === "duration") return time || b.reports_total - a.reports_total || name;
      if ((a.rate === null) !== (b.rate === null)) return a.rate === null ? 1 : -1;
      return (sort === "lowest" ? a.rate - b.rate : b.rate - a.rate) || time || name;
    });

    const sum = (field, list = rows) => list.reduce((s, t) => s + (t[field] || 0), 0);
    const measured = rows.filter(t => t.tracked);
    const eligible = measured.filter(t => t.rate !== null);
    const total = sum("active_ms", eligible);
    const maxTime = rows.reduce((m, t) => Math.max(m, t.active_ms || 0), 1);
    const maxReports = rows.reduce((m, t) => Math.max(m, t.reports_total), 1);
    $("stats-count").textContent = rows.length;
    $("stats-hours").textContent = playDuration(measured.length ? sum("active_ms") : null);
    $("stats-reports").textContent = sum("reports_total").toLocaleString();
    $("stats-rate").textContent = rateText(total ? sum("reports", eligible) * 3600000 / total : null);
    $("stats-crashes").textContent = sum("crashes_total").toLocaleString();
    $("stats-status").textContent = stats.note || (measured.length + " of " + rows.length +
      " testers have time data. Game time excludes the launcher, Quick Menu and stalled sessions.");
    const headings = $("stats-body").closest("table").tHead.rows[0].cells;
    const rendered = rows.map(t => {
      const tr = el("tr");
      const cell = (text, style = "") => {
        const td = el("td", style, text);
        td.dataset.label = headings[tr.children.length].textContent;
        tr.append(td);
        return td;
      };
      const bar = (td, percent) => {
        const track = el("span", "stats-bar"), fill = el("i");
        track.setAttribute("aria-hidden", "true");
        fill.style.width = percent * 100 + "%";
        track.append(fill);
        td.append(track);
      };
      const name = el("div", "tester-table-cell"), av = el("span", "tester-avatar sm", avatarInitials(t.name));
      av.style.background = avatarColor(t.id);
      const info = el("div", "tester-table-meta");
      info.append(el("span", "tester-display-name", beautifyTesterName(t.name)),
        el("small", "", t.short + (t.revoked ? " · Revoked" : "")));
      name.append(av, info);
      cell().append(name);
      const time = cell(t.tracked ? playDuration(t.active_ms) : "Untracked", t.tracked ? "" : "stats-untracked");
      if (t.tracked) {
        bar(time, t.active_ms / maxTime);
        const since = new Date(t.tracking_since);
        time.append(el("small", "", t.tracking_limited ? "Tracking limited" :
          "Since " + since.toLocaleDateString(undefined, {month:"short", day:"numeric", year:"numeric"})));
        time.title = "Tracking began " + since.toLocaleString() + " · " + (t.active_ms / 60000).toFixed(2) + " minutes";
      }
      const reports = cell(t.reports_total.toLocaleString());
      bar(reports, t.reports_total / maxReports);
      if (t.tracked && t.reports !== t.reports_total)
        reports.append(el("small", "", t.reports + " since tracking"));
      const rate = cell();
      rate.append(el("span", t.rate == null ? "stats-untracked" : "rate", rateText(t.rate)));
      if (t.rate !== null && t.active_ms < 600000) rate.append(el("small", "", "Under 10 min"));
      const per = cell(playDuration(t.timePer));
      if (t.rate === 0) per.append(el("small", "", "No reports yet"));
      cell(t.crashes_total.toLocaleString());
      cell(t.interruptions_total.toLocaleString());
      return tr;
    });
    $("stats-body").replaceChildren(...rendered);
    $("stats-empty").classList.toggle("hidden", rows.length !== 0);
  }

  async function loadTestersAndSettings() {
    const [tData, sData] = await Promise.all([
      apiFetch("/admin/api/testers"),
      apiFetch("/admin/api/settings"),
    ]);
    syncField($("gate-min-rev-input"), sData.min_git_rev || "");
    $("top-min-rev").textContent = sData.min_git_rev ? `${sData.min_git_rev}+` : "Any";
    if (Array.isArray(tData.connected_testers)) {
      state.connectedTesters = tData.connected_testers;
      renderPresenceBar();
    }

    const tbody = $("testers-tbody");
    const headings = tbody.closest("table").tHead.rows[0].cells;
    const rows = [];
    for (const t of tData.testers || []) {
      const tr = el("tr");

      const tdName = el("td");
      const nameWrap = el("div", "tester-table-cell");
      const av = el("span", "tester-avatar sm", avatarInitials(t.name));
      av.style.background = avatarColor(t.id);
      const nameMeta = el("div", "tester-table-meta");
      nameMeta.appendChild(el("span", "tester-display-name", beautifyTesterName(t.name)));
      nameMeta.appendChild(makeShortIdChip(t.short_id, t.id));
      nameWrap.append(av, nameMeta);
      tdName.appendChild(nameWrap);
      tr.appendChild(tdName);

      const tdPres = el("td");
      if (t.is_online && t.session_state === "playing") {
        const pWrap = el("div", "badge-row");
        pWrap.appendChild(el("span", "badge activity-playing", t.current_title ? `Playing: ${t.current_title}` : "Playing"));
        if (t.current_program_id) pWrap.appendChild(el("span", "badge neutral mono", t.current_program_id));
        tdPres.appendChild(pWrap);
      } else if (t.is_online) {
        tdPres.appendChild(el("span", "badge activity-menu", "Online · Home Menu"));
      } else {
        tdPres.appendChild(el("span", "badge activity-offline", "Offline"));
      }
      tr.appendChild(tdPres);

      const tdPref = el("td");
      tdPref.appendChild(el("code", "", `${t.key_prefix}...`));
      tr.appendChild(tdPref);
      const tdStatus = el("td");
      tdStatus.appendChild(el("span", t.revoked ? "badge bad" : "badge good", t.revoked ? "Revoked" : "Active"));
      tr.appendChild(tdStatus);
      tr.appendChild(el("td", "mono", t.last_git_rev || "-"));
      const tdModel = el("td");
      const hwWrap = el("div", "badge-row");
      if (t.last_sim_fat_slim) {
        hwWrap.appendChild(el("span", "badge warn", "Fat/Slim Sim"));
      } else if (t.last_ps5_model) {
        hwWrap.appendChild(el("span", "", t.last_ps5_model));
      }
      const bindPref = t.bound_hardware_id_prefix || (t.bound_hardware_id ? String(t.bound_hardware_id).slice(0, 8) : "");
      if (t.hardware_bound && bindPref) {
        const bBadge = el("span", "badge good mono", `Bound (${bindPref}…)`);
        if (t.bound_at) {
          bBadge.title = `Bound ${new Date(t.bound_at * 1000).toISOString().replace("T", " ").replace(".000Z", " UTC")}`;
        }
        hwWrap.appendChild(bBadge);
      } else {
        hwWrap.appendChild(el("span", "badge neutral", "Unbound"));
      }
      tdModel.appendChild(hwWrap);
      tr.appendChild(tdModel);
      const lastSeenIso = t.presence_updated_at || t.last_seen_at || "";
      const tdSeen = el("td", "", lastSeenIso ? formatRelativeAge(lastSeenIso, t.seen_seconds_ago) : "-");
      if (lastSeenIso) tdSeen.title = lastSeenIso.replace("T", " ").replace("Z", " UTC");
      tr.appendChild(tdSeen);

      const tdAct = el("td", "row-actions");
      if (!t.revoked) {
        const dlBtn = el("button", "btn secondary small", "tester.ini");
        dlBtn.addEventListener("click", () => {
          window.location.href = `/admin/api/testers/${encodeURIComponent(t.id)}/ini`;
        });
        const revBtn = el("button", "btn danger small", "Revoke");
        revBtn.addEventListener("click", async () => {
          await apiFetch(`/admin/api/testers/${encodeURIComponent(t.id)}/revoke`, { method: "POST" });
          showToast(`Revoked key for ${t.name}`);
          await loadTestersAndSettings();
        });
        tdAct.append(dlBtn, revBtn);
      } else {
        tdAct.appendChild(el("span", "muted", "Revoked"));
      }
      tr.appendChild(tdAct);
      // The mobile roster presents these four columns as labelled fields.
      for (const i of [2, 4, 5, 6]) tr.cells[i].dataset.label = headings[i].textContent;
      rows.push(tr);
    }
    $("tester-count").textContent = String(rows.length);
    $("testers-empty").classList.toggle("hidden", rows.length > 0);
    tbody.closest("table").classList.toggle("hidden", rows.length === 0);
    tbody.replaceChildren(...rows);
  }

  async function mintTesterKey() {
    const name = $("mint-tester-name").value.trim();
    if (!name) {
      showToast("Enter a tester name first", true);
      return;
    }
    const res = await apiFetch("/admin/api/testers", {
      method: "POST",
      body: { name },
    });
    $("mint-tester-name").value = "";
    state.mintedIniText = res.ini || "";
    $("minted-ini-preview").textContent = state.mintedIniText;
    $("minted-result").querySelector("details").open = false;
    $("minted-result").classList.remove("hidden");
    showToast(`Minted tester key for ${res.tester.name}`);
    await loadTestersAndSettings();
  }

  function downloadTextFile(filename, content) {
    const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  // ------------------------------------------------------------------
  // WebSocket Live Stream
  // ------------------------------------------------------------------
  function setWsUi(mode, label) {
    const pill = $("ws-pill");
    pill.classList.remove("live", "connecting", "offline");
    pill.classList.add(mode);
    $("ws-text").textContent = label;
  }

  function connectWs() {
    if (state.ws && (state.ws.readyState === WebSocket.OPEN || state.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${window.location.host}/admin/ws`;
    setWsUi("connecting", "Connecting");
    const ws = new WebSocket(wsUrl);
    state.ws = ws;

    ws.addEventListener("open", () => {
      state.wsConnected = true;
      setWsUi("live", "Connected");
    });

    ws.addEventListener("message", async (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.type === "hello") {
          updateSummaryBar(msg.data);
          await loadFeed();
          return;
        }
        if (msg.type === "presence_updated") {
          const d = msg.data || {};
          if (Array.isArray(d.connected_testers)) {
            state.connectedTesters = d.connected_testers;
            renderPresenceBar();
          }
          if (d.summary) updateSummaryBar(d.summary);
          if (state.activeTab === "testers") await loadTestersAndSettings();
          return;
        }
        if (state.activeTab === "statistics" &&
            ["report_created", "report_updated", "report_completed", "crash_created", "report_deleted", "crash_deleted"].includes(msg.type)) loadStatistics();
        if (["crash_created", "report_created", "report_updated", "report_completed", "triage_updated",
             "item_vetted", "report_deleted", "crash_deleted"].includes(msg.type)) {
          await loadFeed();
        }
        if (msg.type === "ai_queue_updated") {
          if (msg.data?.summary) updateSummaryBar(msg.data.summary);
          // Newly vetted items also emit item_vetted. A status change only emits this event.
          if (msg.data?.status) await loadFeed();
          if (state.activeTab === "ai-queue") await loadAiQueue();
          if (state.activeTab === "processed") await loadProcessed({ preserveSelection: true });
        }
        if (msg.type === "processed_updated") {
          if (msg.data?.summary) updateSummaryBar(msg.data.summary);
          if (state.activeTab === "processed") {
            await loadProcessed({ preserveSelection: true });
          } else if (state.activeTab === "feed" && msg.data?.action === "promoted") {
            await loadFeed(true);
          }
        }
        if (msg.type === "settings_updated") {
          const rev = msg.data?.min_git_rev || "";
          $("top-min-rev").textContent = rev ? `${rev}+` : "Any";
          syncField($("gate-min-rev-input"), rev);
        }
      } catch (_err) {
        // Ignore malformed WS message
      }
    });

    ws.addEventListener("close", () => {
      state.wsConnected = false;
      setWsUi("offline", "Reconnecting");
      window.setTimeout(connectWs, 3000);
    });
  }

  // ------------------------------------------------------------------
  // Bootstrap & Events
  // ------------------------------------------------------------------
  function wireEvents() {
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    const onlineChip = $("top-online-chip");
    if (onlineChip) {
      onlineChip.addEventListener("click", () => switchTab("testers"));
    }

    const refilter = () => {
      if (state.reportLink) {
        ++state.selectionRequest;
        state.reportLink = null;
      }
      if (linkedReport()) history.replaceState(null, "", location.pathname + location.search);
      loadFeed().catch(() => showToast("Couldn’t refresh the inbox.", true));
    };
    window.addEventListener("hashchange", () => {
      if (!state.pollTimer || document.body.classList.contains("locked")) return;
      if (followReportLink()) loadFeed().catch(() => showToast("Couldn’t refresh the inbox.", true));
    });
    document.addEventListener("visibilitychange", reconcileFeed);
    ["filter-category", "filter-model", "filter-vet"].forEach((id) => {
      $(id).addEventListener("change", refilter);
    });
    $("filter-search").addEventListener("input", refilter);
    $("clear-filters").addEventListener("click", () => {
      for (const id of ["filter-search", "filter-category", "filter-model", "filter-vet"]) {
        $(id).value = "";
      }
      $("filter-search").focus();
      refilter();
    });
    $("btn-refresh-feed").addEventListener("click", () =>
      loadFeed().catch(() => showToast("Couldn’t refresh the inbox.", true)));

    document.querySelectorAll(".mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.viewMode = btn.dataset.view;
        setViewMode(state.viewMode);
      });
    });
    $("diff-context").addEventListener("click", () => {
      showExact = !showExact;
      presentDiff();
    });

    $("wipe-range").addEventListener("input", (e) => updateWipePercent(e.target.value));
    const wipeFrame = $("wipe-frame");
    let dragging = false;
    const moveWipe = (clientX) => {
      const rect = wipeFrame.getBoundingClientRect();
      if (rect.width <= 0) return;
      const pct = ((clientX - rect.left) / rect.width) * 100;
      updateWipePercent(pct);
    };
    wipeFrame.addEventListener("pointerdown", (e) => {
      dragging = true;
      wipeFrame.setPointerCapture(e.pointerId);
      moveWipe(e.clientX);
    });
    wipeFrame.addEventListener("pointermove", (e) => {
      if (dragging) moveWipe(e.clientX);
    });
    wipeFrame.addEventListener("pointerup", () => { dragging = false; });
    wipeFrame.addEventListener("pointercancel", () => { dragging = false; });

    $("seq-scrubber").addEventListener("input", (e) => {
      stopSeqPlayback();
      applySeqFrame(Number(e.target.value));
    });
    $("seq-source-select").addEventListener("change", (e) => {
      const v = e.target.value;
      if (v === "ps5") updateWipePercent(100);
      else if (v === "replay") updateWipePercent(0);
      else updateWipePercent(50);
    });
    $("seq-play-btn").addEventListener("click", () => {
      if (state.seqTimer !== null) {
        stopSeqPlayback();
        return;
      }
      $("seq-play-btn").textContent = "Pause";
      state.seqTimer = window.setInterval(() => {
        if (diffPending && state.viewMode === "diff") return;
        const maxF = Number($("seq-scrubber").max) || 5;
        applySeqFrame((state.seqFrame + 1) % (maxF + 1));
      }, 240);
    });

    document.querySelectorAll(".detail-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (!state.selected || state.detailTab === btn.dataset.detail) return;
        state.detailTab = btn.dataset.detail;
        renderReportView();
        $("detail-output").scrollTop = 0;
        $("inspector-content").scrollTop = 0;
      });
    });
    $("detail-filter").addEventListener("input", renderDetailOutput);
    $("audio-play").addEventListener("click", () => player?.source ? pauseAudio() : playAudio());
    $("audio-seek").addEventListener("input", e => {
      if (!player) return;
      const position = e.target.valueAsNumber;
      const playing = Boolean(player.source);
      pauseAudio();
      player.position = position;
      updateAudio();
      if (playing && position < player.clip.frames) playAudio();
    });
    window.addEventListener("pagehide", pauseAudio);
    document.addEventListener("visibilitychange", () => { if (document.hidden) pauseAudio(); });

    $("btn-vet-ai").addEventListener("click", () => submitVet("vet"));
    $("btn-vet-golden").addEventListener("click", () => submitVet("golden"));
    $("btn-vet-merge").addEventListener("click", () => submitVet("merge"));
    $("btn-vet-dismiss").addEventListener("click", () => submitVet("dismiss"));

    $("ai-status-filter").addEventListener("change", () => loadAiQueue());
    $("btn-refresh-ai").addEventListener("click", () => loadAiQueue());
    $("btn-copy-ai-md").addEventListener("click", async () => {
      if (!state.selectedTicket) return;
      await navigator.clipboard.writeText(state.selectedTicket.markdown);
      showToast("Copied Markdown AI prompt bundle");
    });
    $("btn-copy-ai-json").addEventListener("click", async () => {
      if (!state.selectedTicket) return;
      await navigator.clipboard.writeText(JSON.stringify(state.selectedTicket.bundle, null, 2));
      showToast("Copied JSON AI bundle");
    });
    $("btn-mark-ai-fixed").addEventListener("click", () => markSelectedTicketFixed());

    $("processed-filter").addEventListener("change", () => {
      state.selectedProcessed = null;
      stopProcessedSeqPlayback();
      renderProcessedInspector();
      loadProcessed({ preserveSelection: false }).catch(() => showToast("Couldn’t load processed tickets.", true));
    });
    $("btn-refresh-processed").addEventListener("click", () =>
      loadProcessed({ preserveSelection: true }).catch(() => showToast("Couldn’t refresh processed tickets.", true)));
    $("btn-proc-reverify").addEventListener("click", triggerProcessedReverify);
    $("btn-proc-promote").addEventListener("click", openPromoteGoldenDialog);
    $("btn-proc-archive").addEventListener("click", openArchiveProcessedDialog);

    document.querySelectorAll(".proc-pair-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.procPair = btn.dataset.procPair;
        applyProcessedVisualState();
      });
    });
    document.querySelectorAll(".proc-mode-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.procViewMode = btn.dataset.procView;
        applyProcessedVisualState();
      });
    });

    $("proc-wipe-range").addEventListener("input", (e) => updateProcessedWipePercent(e.target.value));
    const procWipeFrame = $("proc-wipe-frame");
    let procDragging = false;
    const moveProcWipe = (clientX) => {
      const rect = procWipeFrame.getBoundingClientRect();
      if (rect.width <= 0) return;
      const pct = ((clientX - rect.left) / rect.width) * 100;
      updateProcessedWipePercent(pct);
    };
    procWipeFrame.addEventListener("pointerdown", (e) => {
      procDragging = true;
      procWipeFrame.setPointerCapture(e.pointerId);
      moveProcWipe(e.clientX);
    });
    procWipeFrame.addEventListener("pointermove", (e) => {
      if (procDragging) moveProcWipe(e.clientX);
    });
    procWipeFrame.addEventListener("pointerup", () => { procDragging = false; });
    procWipeFrame.addEventListener("pointercancel", () => { procDragging = false; });

    $("proc-seq-scrubber").addEventListener("input", (e) => {
      stopProcessedSeqPlayback();
      state.procSeqFrame = Number(e.target.value);
      applyProcessedVisualState();
    });
    $("proc-seq-play-btn").addEventListener("click", () => {
      if (state.procSeqTimer !== null) {
        stopProcessedSeqPlayback();
        return;
      }
      $("proc-seq-play-btn").textContent = "Pause";
      state.procSeqTimer = window.setInterval(() => {
        const frames = state.selectedProcessed?.frames || [];
        if (frames.length <= 1) {
          stopProcessedSeqPlayback();
          return;
        }
        state.procSeqFrame = (state.procSeqFrame + 1) % frames.length;
        applyProcessedVisualState();
      }, 240);
    });

    $("promote-golden-id").addEventListener("input", updatePromoteSubmitState);
    $("promote-confirm-check").addEventListener("change", updatePromoteSubmitState);
    $("promote-cancel").addEventListener("click", () => $("promote-golden-dialog").close());
    $("promote-golden-form").addEventListener("submit", submitPromoteGolden);

    $("archive-cancel").addEventListener("click", () => $("archive-processed-dialog").close());
    $("archive-processed-form").addEventListener("submit", submitArchiveProcessed);

    function onSubmit(form, submit, action) {
      form.addEventListener("submit", async (event) => {
        event.preventDefault();
        if (submit.disabled) return;
        submit.disabled = true;
        try {
          await action();
        } catch (err) {
          showToast(err.message, true);
        } finally {
          submit.disabled = false;
        }
      });
    }
    onSubmit($("gate-form"), $("btn-save-gate"), async () => {
      const field = $("gate-min-rev-input");
      const rev = field.value.trim();
      await apiFetch("/admin/api/settings", { method: "POST", body: { min_git_rev: rev } });
      if (rev === field.value.trim()) field.value = rev;
      showToast(rev ? `Build gate set to ${rev}` : "All builds allowed");
      await loadTestersAndSettings();
    });
    onSubmit($("mint-form"), $("btn-mint-tester"), mintTesterKey);
    $("btn-download-minted-ini").addEventListener("click", () => {
      if (state.mintedIniText) downloadTextFile("tester.ini", state.mintedIniText);
    });
    $("disk-copy").addEventListener("click", () => copyLocation("path"));
    $("disk-triage").addEventListener("click", () => copyLocation("replay"));
    $("disk-delete").addEventListener("click", reviewRemoval);
    $("remove-cancel").addEventListener("click", () => $("remove-dialog").close());
    $("remove-confirm").addEventListener("click", confirmRemoval);
    $("remove-dialog").addEventListener("close", () => { removal = null; });
    $("remove-dialog").addEventListener("cancel", e => { if (removal?.sending) e.preventDefault(); });
    $("stats-refresh").addEventListener("click", loadStatistics);
    $("stats-sort").addEventListener("change", renderStatistics);
    $("stats-filter").addEventListener("change", renderStatistics);
    $("stats-search").addEventListener("input", renderStatistics);
    $("btn-refresh-testers").addEventListener("click", () => loadTestersAndSettings());

    $("btn-logout").addEventListener("click", async () => {
      try {
        await apiFetch("/admin/api/logout", { method: "POST" });
        window.location.reload();
      } catch (err) {
        showToast(err.message, true);
      }
    });
    $("toggle-token").addEventListener("click", () => {
      setTokenVisible($("auth-token-input").type === "password");
    });
    $("auth-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const token = $("auth-token-input").value;
      const submit = e.currentTarget.querySelector("button[type=submit]");
      submit.disabled = true;
      setTokenVisible(false);
      try {
        await apiFetch("/admin/api/auth", { method: "POST", body: { token } });
        await initAfterAuth();
      } catch (err) {
        $("auth-error").textContent = err.message;
        $("auth-error").classList.remove("hidden");
        $("auth-token-input").select();
      } finally {
        submit.disabled = false;
      }
    });
  }

  function linkedReport() {
    return /^#report=([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})$/.exec(location.hash)?.[1];
  }

  function followReportLink() {
    const linked = linkedReport();
    if (!linked && !state.reportLink) return false;
    ++state.selectionRequest;
    if (linked) {
      // A private link locates a single report, even outside the latest 100.
      for (const id of ["filter-category", "filter-model", "filter-vet"]) $(id).value = "";
      $("filter-search").value = linked;
      if (state.selected && state.selected.id !== linked) {
        stopSeqPlayback();
        state.selected = null;
        renderInspector();
      }
      if (state.activeTab !== "feed") switchTab("feed");
    } else if ($("filter-search").value === state.reportLink.id) {
      $("filter-search").value = "";
    }
    state.reportLink = linked ? {id:linked, pending:true} : null;
    return true;
  }

  function reconcileFeed() {
    if (document.hidden || document.body.classList.contains("locked") ||
        state.pollTimer === null || state.feedLoading) return;
    // An open socket is not proof that every notification reached us.
    if (state.wsConnected && (state.activeTab !== "feed" ||
        (!state.reportLink?.pending && Date.now() - state.feedCheckedAt < 30000))) return;
    loadFeed(true).catch(() => {});
  }

  async function initAfterAuth() {
    followReportLink();
    await loadFeed();
    closeAuthModal();
    connectWs();
    if (state.pollTimer === null) {
      state.pollTimer = window.setInterval(() => {
        if (state.activeTab === "statistics" && !stats.loading && !document.hidden &&
            !document.body.classList.contains("locked") && Date.now() - stats.last > 20000)
          loadStatistics();
        reconcileFeed();
        if (state.wsConnected && state.connectedTesters.length > 0) {
          renderPresenceBar();
        }
      }, 10000);
    }
  }

  async function boot() {
    wireEvents();
    try {
      const status = await apiFetch("/admin/api/auth/status");
      $("btn-logout").classList.toggle("hidden", !status.auth_required);
      if (status.auth_required && !status.authenticated) {
        openAuthModal();
        return;
      }
      await initAfterAuth();
    } catch (_err) {
      openAuthModal();
    }
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
