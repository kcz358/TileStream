const D = window.SUPPL;
const $ = (id) => document.getElementById(id);
const fmt = (n) => n.toLocaleString("en-US");
const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const esc = (s) => s.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]));

function tabs(container, items, labelFn, onSelect) {
  container.innerHTML = "";
  const buttons = [];
  items.forEach((item, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.role = "tab";
    b.textContent = labelFn(item);
    b.onclick = () => {
      buttons.forEach((x, j) => {
        x.classList.toggle("active", j === i);
        x.setAttribute("aria-selected", j === i ? "true" : "false");
      });
      onSelect(item, i);
    };
    buttons.push(b);
    container.appendChild(b);
  });
  if (buttons[0]) buttons[0].click();
}

function table(el, caption, headers, rows) {
  el.innerHTML =
    `<caption>${caption}</caption>` +
    `<thead><tr>${headers.map((h) => `<th>${h}</th>`).join("")}</tr></thead>` +
    `<tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody>`;
}

function loadVideo(v, src, poster) {
  if (poster) v.poster = poster;
  else v.removeAttribute("poster");
  v.src = src;
  v.load();
}

// ---- Hero 3-panel auto-playing codec teaser ----
function initHero() {
  const heroClips = D.codec.filter((c) => c.hero_video);
  const v = $("hero-video");
  const toggleBtn = $("hero-toggle");
  let current = heroClips[0];

  function updateHeroText() {
    if (!current) return;
    const fps = current.hero_fps || 15;
    const idx = Math.min(current.frames - 1, Math.max(0, Math.floor((v.currentTime || 0) * fps)));
    const m = current.merge_series[idx];
    const s = current.select_series[idx];
    const red = (current.dense / Math.max(1, m)).toFixed(1);
    const cov = Math.round((100 * s) / Math.max(1, current.dense));
    $("hero-ours-meta").textContent = `${m} tok (${red}× fewer) · 100% spatial coverage`;
    $("hero-sel-meta").textContent = `${s} tok · only ${cov}% of frame kept`;
  }

  v.addEventListener("timeupdate", updateHeroText);
  if (toggleBtn) {
    toggleBtn.onclick = () => {
      if (v.paused) {
        v.play().catch(() => {});
        toggleBtn.textContent = "Pause";
      } else {
        v.pause();
        toggleBtn.textContent = "Play";
      }
    };
  }

  tabs($("hero-tabs"), heroClips, (c) => c.title, (c) => {
    current = c;
    loadVideo(v, c.hero_video, c.hero_poster);
    $("hero-badge").textContent = `${c.reduction.toFixed(1)}× fewer tokens · 100% coverage`;
    v.play().catch(() => {});
    if (toggleBtn) toggleBtn.textContent = "Pause";
    updateHeroText();
  });
}

// ---- Method figure switcher ----
function initMethodTabs() {
  const btns = document.querySelectorAll(".figure-tabs button");
  btns.forEach((b) => {
    b.onclick = () => {
      btns.forEach((x) => {
        const active = x === b;
        x.classList.toggle("active", active);
        x.setAttribute("aria-selected", active ? "true" : "false");
      });
      const target = b.dataset.fig;
      $("fig-overview").hidden = target !== "overview";
      $("fig-architecture").hidden = target !== "architecture";
    };
  });
}

// ---- Interactive 4-panel HD Codec Explorer ----
function initCodec() {
  const list = D.codec;
  const viewer = $("codec-viewer");
  const video = $("codec-video");
  const chart = $("codec-chart");
  const fullscreen = $("codec-fullscreen");
  let selected = list[0];
  let lastFrame = -1;
  let frameCb = null;

  const pad = { l: 42, r: 10, t: 10, b: 24 };
  const W = 900, H = 180;
  const xAt = (i, n) => pad.l + (i / Math.max(1, n - 1)) * (W - pad.l - pad.r);
  const yAt = (val, ymax) => H - pad.b - (val / Math.max(1, ymax)) * (H - pad.t - pad.b);

  function updateLabels(frame) {
    if (!selected) return;
    const idx = Math.max(0, Math.min(selected.frames - 1, frame));
    const isI = selected.gop_frames.includes(idx);
    const m = selected.merge_series[idx];
    const s = selected.select_series[idx];
    const red = (selected.dense / Math.max(1, m)).toFixed(1);
    const cov = Math.round((100 * s) / Math.max(1, selected.dense));
    $("codec-dense-count").textContent = `${selected.dense} tok`;
    $("codec-gop-tag").textContent = isI ? "GOP I-frame (full grid)" : "P-frame (adaptive merge)";
    $("codec-merge-count").textContent = `${m} tok · ${red}× fewer · 100% cov`;
    $("codec-select-count").textContent = `${s} tok · ${cov}% cov`;
    $("codec-frame-meta").textContent = `Frame ${idx + 1}/${selected.frames}${isI ? " (I-frame)" : " (P-frame)"}`;

    const playhead = $("codec-playhead");
    if (playhead) {
      const px = xAt(idx, selected.frames).toFixed(1);
      playhead.setAttribute("x1", px);
      playhead.setAttribute("x2", px);
    }
  }

  function syncFromTime(t) {
    if (!selected) return;
    const fps = selected.fps || 12;
    const idx = Math.max(0, Math.min(selected.frames - 1, Math.floor((t || 0) * fps)));
    if (idx !== lastFrame) {
      lastFrame = idx;
      updateLabels(idx);
    }
  }

  function cancelFrameLoop() {
    if (frameCb !== null && typeof video.cancelVideoFrameCallback === "function") {
      video.cancelVideoFrameCallback(frameCb);
    }
    frameCb = null;
  }

  function startFrameLoop() {
    if (typeof video.requestVideoFrameCallback !== "function" || frameCb !== null) return;
    const tick = (_, meta) => {
      frameCb = null;
      syncFromTime(meta.mediaTime);
      if (!video.paused && !video.ended) startFrameLoop();
    };
    frameCb = video.requestVideoFrameCallback(tick);
  }

  video.addEventListener("play", startFrameLoop);
  video.addEventListener("pause", () => { cancelFrameLoop(); syncFromTime(video.currentTime); });
  video.addEventListener("seeked", () => syncFromTime(video.currentTime));
  video.addEventListener("timeupdate", () => syncFromTime(video.currentTime));

  function drawChart(c) {
    const n = c.frames;
    const ymax = Math.ceil(c.dense / 50) * 50;
    const path = (arr) => arr.map((val, i) => `${i ? "L" : "M"}${xAt(i, n).toFixed(1)},${yAt(val, ymax).toFixed(1)}`).join("");
    const area = (arr) =>
      path(arr) + `L${xAt(n - 1, n).toFixed(1)},${yAt(0, ymax).toFixed(1)}L${xAt(0, n).toFixed(1)},${yAt(0, ymax).toFixed(1)}Z`;
    const gops = c.gop_frames
      .map((f) => `<line x1="${xAt(f, n).toFixed(1)}" x2="${xAt(f, n).toFixed(1)}" y1="${pad.t}" y2="${H - pad.b}" stroke="#e2e8f0" stroke-width="1"/>`)
      .join("");
    const ticks = [0, Math.round(ymax / 2), ymax]
      .map((val) => `<text x="${pad.l - 6}" y="${yAt(val, ymax) + 4}" text-anchor="end" font-size="11" fill="#6b7280">${val}</text>`)
      .join("");
    const yd = yAt(c.dense, ymax).toFixed(1);
    chart.innerHTML =
      gops +
      ticks +
      `<line x1="${pad.l}" x2="${W - pad.r}" y1="${yd}" y2="${yd}" stroke="#94a3b8" stroke-dasharray="5 4" stroke-width="1.5"/>` +
      `<path d="${area(c.merge_series)}" fill="rgba(10, 124, 113, 0.14)"/>` +
      `<path d="${path(c.select_series)}" fill="none" stroke="#c94a63" stroke-width="1.4" opacity="0.8"/>` +
      `<path d="${path(c.merge_series)}" fill="none" stroke="#0a7c71" stroke-width="2.1"/>` +
      `<line id="codec-playhead" x1="${pad.l}" x2="${pad.l}" y1="${pad.t}" y2="${H - pad.b}" stroke="#111827" stroke-width="1.5" stroke-dasharray="2 2"/>` +
      `<text x="${pad.l}" y="${H - 5}" font-size="11" fill="#6b7280">Frame 1</text>` +
      `<text x="${W - pad.r}" y="${H - 5}" text-anchor="end" font-size="11" fill="#6b7280">Frame ${n}</text>`;
  }

  // Click anywhere on the token curve to jump directly to that frame!
  chart.addEventListener("click", (ev) => {
    if (!selected) return;
    const rect = chart.getBoundingClientRect();
    const svgX = ((ev.clientX - rect.left) / rect.width) * W;
    const frac = Math.max(0, Math.min(1, (svgX - pad.l) / (W - pad.l - pad.r)));
    const targetFrame = Math.round(frac * (selected.frames - 1));
    video.currentTime = targetFrame / (selected.fps || 12);
    updateLabels(targetFrame);
  });

  if (fullscreen && document.fullscreenEnabled && viewer.requestFullscreen) {
    fullscreen.hidden = false;
    fullscreen.onclick = () => {
      if (document.fullscreenElement === viewer) document.exitFullscreen().catch(() => {});
      else viewer.requestFullscreen().catch(() => {});
    };
    document.addEventListener("fullscreenchange", () => {
      const active = document.fullscreenElement === viewer;
      fullscreen.textContent = active ? "Exit Fullscreen" : "Fullscreen";
    });
  }

  tabs($("codec-tabs"), list, (c) => c.title, (c) => {
    cancelFrameLoop();
    selected = c;
    lastFrame = -1;
    viewer.style.setProperty("--codec-ratio", c.ratio || "16 / 9");
    loadVideo(video, c.video, c.poster);
    drawChart(c);
    updateLabels(0);
    $("codec-caption").textContent = c.note;
  });

  table(
    $("codec-table"),
    "Mean visual tokens per frame across codec clips (adaptive GOPs)",
    ["Clip", "Frames", "GOPs", "Dense", "TileStream (Ours)", "Reduction", "Patch Selection", "Spatial Coverage (Ours / Selection)"],
    list.map((c) => [
      c.title,
      c.frames,
      c.gops,
      c.dense,
      `<strong>${c.merge.toFixed(1)}</strong>`,
      `<strong>${c.reduction.toFixed(1)}&times;</strong>`,
      c.select.toFixed(1),
      `<strong>100%</strong> / ${(100 * c.select_coverage).toFixed(0)}%`,
    ])
  );
}

// ---- Transcript player shared by demos and data examples ----
function transcriptPlayer(video, list, entries, onTick) {
  list.innerHTML = entries
    .map(
      (e, i) =>
        `<li class="${e.kind}" data-i="${i}" data-t="${e.t}" tabindex="0" role="button" aria-label="Seek to ${mmss(e.t)}">` +
        `<span class="t">${mmss(e.t)}</span>` +
        `<span>${e.who ? `<span class="who">${e.who}</span>` : ""}${esc(e.text)}</span></li>`
    )
    .join("");
  const items = [...list.children];
  items.forEach((li, i) => {
    li.dataset.show = entries[i].show;
    li.onclick = () => {
      video.currentTime = Math.max(0, +li.dataset.t - 1.0);
      video.play().catch(() => {});
    };
    li.onkeydown = (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        li.click();
      }
    };
  });

  let last = -1;
  video.ontimeupdate = () => {
    const t = video.currentTime || 0;
    let cur = -1;
    items.forEach((li, i) => {
      const future = +li.dataset.show > t;
      li.classList.toggle("future", future);
      if (!future) cur = i;
    });
    if (cur !== last) {
      items.forEach((li, i) => li.classList.toggle("current", i === cur));
      if (cur >= 0) {
        const li = items[cur];
        list.scrollTop = Math.max(0, li.offsetTop - list.offsetTop - list.clientHeight / 2 + li.clientHeight);
      }
      last = cur;
    }
    if (onTick) onTick(t);
  };
  video.ontimeupdate();
}

// ---- Real-Time Streaming Demos with Live Codec View Toggle ----
function initDemos() {
  const v = $("demo-video");
  const toggleBtns = document.querySelectorAll("#demo-view-toggle button");
  let currentDemo = D.demos[0];
  let viewMode = "orig";

  function updateMeter(t) {
    if (!currentDemo || !currentDemo.windows.length) return;
    const sec = Math.min(currentDemo.windows.length - 1, Math.max(0, Math.floor(t)));
    const w = currentDemo.windows[sec];
    const dense = currentDemo.stats.dense_per_s || 2800;
    const vt = w ? w.vt : Math.round(currentDemo.stats.vt_per_s);
    const pct = Math.min(100, Math.max(4, (100 * vt) / dense));
    const red = (dense / Math.max(1, vt)).toFixed(1);
    $("demo-live-sec").textContent = `Window ${mmss(sec)} · ${viewMode === "codec" ? "Codec Tile View" : "Original HD"}`;
    $("demo-live-tok").textContent = `${fmt(vt)} vs ${fmt(dense)} visual tok/s (${red}× fewer)`;
    $("demo-meter-fill").style.width = `${pct.toFixed(1)}%`;
  }

  function setMode(mode) {
    if (!currentDemo) return;
    viewMode = mode;
    toggleBtns.forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
    const wasPlaying = !v.paused && !v.ended;
    const savedTime = v.currentTime || 0;
    const targetSrc = mode === "codec" && currentDemo.codec_video ? currentDemo.codec_video : currentDemo.video;
    if (v.getAttribute("src") !== targetSrc) {
      v.src = targetSrc;
      v.load();
      v.addEventListener(
        "loadedmetadata",
        () => {
          v.currentTime = Math.min(savedTime, v.duration || savedTime);
          if (wasPlaying) v.play().catch(() => {});
          updateMeter(v.currentTime);
        },
        { once: true }
      );
    } else {
      updateMeter(savedTime);
    }
  }

  toggleBtns.forEach((b) => {
    b.onclick = () => setMode(b.dataset.mode);
  });

  tabs($("demo-tabs"), D.demos, (d) => d.title, (d) => {
    currentDemo = d;
    const s = d.stats;
    const targetSrc = viewMode === "codec" && d.codec_video ? d.codec_video : d.video;
    loadVideo(v, targetSrc, d.poster);
    $("demo-meta").innerHTML = `<b>${esc(d.task)}</b> &middot; ${esc(d.source)}`;
    $("demo-stats").innerHTML = [
      [`${fmt(Math.round(s.vt_per_s))}`, `visual tok/s (dense ${fmt(s.dense_per_s)})`],
      [`${s.reduction.toFixed(1)}&times;`, "token reduction at 8 FPS"],
      [`${s.lag_median.toFixed(2)} s`, `median latency (p95 ${s.lag_p95.toFixed(2)} s)`],
      [`${(s.final_ctx / 1000).toFixed(0)}K`, `final context (${mmss(s.seconds)})`],
    ]
      .map(([val, lbl]) => `<div class="stat"><div class="v">${val}</div><div class="k">${lbl}</div></div>`)
      .join("");

    const entries = [];
    d.user.forEach((u) => entries.push({ t: u.s, show: u.s, kind: "user", who: "User", text: u.text }));
    d.windows
      .filter((w) => w.text)
      .forEach((w) => entries.push({ t: w.s, show: w.s + 0.5, kind: "model", who: "TileStream", text: w.text }));
    entries.sort((a, b) => a.show - b.show || a.t - b.t);
    transcriptPlayer(v, $("demo-transcript"), entries, updateMeter);
    updateMeter(0);
  });

  table(
    $("demo-table"),
    "Real-time streaming demos measured with TileStream-9B (8 FPS, closed 1-second GOPs)",
    ["Demo", "Task", "Length", "Responses", "Visual tok/s", "Dense tok/s", "Reduction", "Median Latency"],
    D.demos.map((d) => {
      const s = d.stats;
      return [
        d.title,
        d.task,
        mmss(s.seconds),
        s.responses,
        `<strong>${fmt(Math.round(s.vt_per_s))}</strong>`,
        fmt(s.dense_per_s),
        `<strong>${s.reduction.toFixed(1)}&times;</strong>`,
        `${s.lag_median.toFixed(2)} s`,
      ];
    })
  );
}

// ---- Training Data Explorer ----
function initData() {
  const m = D.mixture;
  table(
    $("mix-types"),
    "Samples by task type",
    ["Task", "Samples", "Share"],
    m.types.map((r) => [r.name, fmt(r.samples), r.pct.toFixed(1) + "%"]).concat([["<b>Total</b>", `<b>${fmt(m.total_samples)}</b>`, "100%"]])
  );
  table(
    $("mix-sources"),
    "Unique video hours by source",
    ["Source", "Hours", "Share"],
    m.sources.map((r) => [r.name, fmt(Math.round(r.hours)), r.pct.toFixed(1) + "%"]).concat([["<b>Total</b>", `<b>${fmt(Math.round(m.total_hours))}</b>`, "100%"]])
  );

  tabs($("data-tabs"), D.examples, (e) => e.category, (e) => {
    const v = $("data-video");
    loadVideo(v, e.web, e.poster);
    $("data-meta").textContent = `${e.category} · ${e.source} · ${mmss(e.duration)}`;
    const entries = e.segments
      .filter((s) => s.text.trim())
      .map((s) => ({
        t: s.time,
        show: s.time,
        kind: s.role === "user" ? "user" : "model",
        who: s.role === "user" ? "User" : "Assistant",
        text: s.text,
      }));
    transcriptPlayer(v, $("data-transcript"), entries);
  });
}

// ---- BibTeX copy ----
function initCopyBib() {
  const btn = $("copy-bib");
  if (!btn) return;
  btn.onclick = () => {
    const text = $("bibtex-code").textContent;
    navigator.clipboard.writeText(text).then(() => {
      btn.textContent = "Copied!";
      setTimeout(() => (btn.textContent = "Copy BibTeX"), 1800);
    }).catch(() => {});
  };
}

initHero();
initMethodTabs();
initCodec();
initDemos();
initData();
initCopyBib();
