const D = window.SUPPL;
const $ = (id) => document.getElementById(id);
const fmt = (n) => n.toLocaleString("en-US");
const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const esc = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

function loadVideo(video, src) {
  video.pause();
  video.poster = src.replace(/^videos\//, "images/posters/").replace(/\.mp4$/, ".jpg");
  video.src = src;
}

function tabs(el, items, label, onSelect) {
  el.innerHTML = "";
  items.forEach((item, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("role", "tab");
    b.setAttribute("aria-selected", "false");
    b.tabIndex = -1;
    b.textContent = label(item);
    b.onclick = () => {
      el.querySelectorAll("button").forEach((x) => {
        x.classList.remove("active");
        x.setAttribute("aria-selected", "false");
        x.tabIndex = -1;
      });
      b.classList.add("active");
      b.setAttribute("aria-selected", "true");
      b.tabIndex = 0;
      onSelect(item);
    };
    b.onkeydown = (event) => {
      const buttons = [...el.children];
      let next = i;
      if (event.key === "ArrowRight") next = (i + 1) % buttons.length;
      else if (event.key === "ArrowLeft") next = (i + buttons.length - 1) % buttons.length;
      else if (event.key === "Home") next = 0;
      else if (event.key === "End") next = buttons.length - 1;
      else return;
      event.preventDefault();
      buttons[next].click();
      buttons[next].focus();
    };
    el.appendChild(b);
    if (i === 0) b.click();
  });
}

function table(el, caption, head, rows, oursRow) {
  el.innerHTML =
    (caption ? `<caption>${caption}</caption>` : "") +
    `<thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead>` +
    `<tbody>${rows.map((r, i) => `<tr${i === oursRow ? ' class="ours"' : ""}>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody>`;
}

// ---- Codec ----
function drawChart(c) {
  const svg = $("codec-chart"), W = 900, H = 180, pad = 26;
  const n = c.merge_series.length, ymax = c.dense * 1.08;
  const x = (i) => pad + (i / Math.max(1, n - 1)) * (W - pad - 6);
  const y = (v) => H - 18 - (v / ymax) * (H - 30);
  const line = (s, color, w) =>
    `<polyline fill="none" stroke="${color}" stroke-width="${w}" vector-effect="non-scaling-stroke" points="${s.map((v, i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ")}"/>`;
  let g = c.gop_frames.map((i) => `<line x1="${x(i)}" x2="${x(i)}" y1="10" y2="${H - 18}" stroke="#c9d6e3" stroke-width="1" vector-effect="non-scaling-stroke"/>`).join("");
  g += `<line x1="${pad}" x2="${W - 6}" y1="${y(c.dense)}" y2="${y(c.dense)}" stroke="var(--dense)" stroke-dasharray="5 4" stroke-width="1.5" vector-effect="non-scaling-stroke"/>`;
  g += line(c.select_series, "var(--select)", 1.4) + line(c.merge_series, "var(--merge)", 1.8);
  [0, Math.round(c.dense / 2), c.dense].forEach((v) => {
    g += `<text x="${pad - 4}" y="${y(v) + 4}" font-size="11" text-anchor="end" fill="#5b6876">${v}</text>`;
  });
  g += `<text x="${W - 6}" y="${H - 3}" font-size="11" text-anchor="end" fill="#5b6876">frame index (${n} frames)</text>`;
  svg.innerHTML = g;
}

function initCodec() {
  const list = D.codec;
  const video = $("codec-video"), viewer = $("codec-viewer"), fullscreen = $("codec-fullscreen");
  let selected, frameRequest, lastFrame = -1;

  function updateLabels(time = video.currentTime) {
    if (!selected) return;
    const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : selected.frames / 8;
    const index = Math.min(selected.frames - 1, Math.max(0, Math.floor(time * selected.frames / duration + 0.00001)));
    if (index === lastFrame) return;
    lastFrame = index;
    $("codec-dense-count").textContent = `${fmt(selected.dense)} tokens`;
    $("codec-merge-count").textContent = `${fmt(selected.merge_series[index])} tokens`;
    $("codec-select-count").textContent = `${fmt(selected.select_series[index])} tokens`;
    $("codec-frame-meta").textContent = `Frame ${index + 1} / ${selected.frames}${selected.gop_frames.includes(index) ? " · GOP reference (I)" : ""}`;
  }

  function updateSize() {
    const ratio = video.videoWidth && video.videoHeight ? video.videoWidth / video.videoHeight : 800 / 448;
    viewer.style.setProperty("--codec-ratio", ratio);
    viewer.style.setProperty("--codec-fit-width", `${Math.max(1, window.innerHeight - 94) * ratio}px`);
  }

  function cancelFrame() {
    if (frameRequest !== undefined) video.cancelVideoFrameCallback(frameRequest);
    frameRequest = undefined;
  }

  function followFrame() {
    if (!video.requestVideoFrameCallback || frameRequest !== undefined) return;
    frameRequest = video.requestVideoFrameCallback((now, metadata) => {
      frameRequest = undefined;
      updateLabels(metadata.mediaTime);
      if (!video.paused && !video.ended) followFrame();
    });
  }

  video.addEventListener("loadedmetadata", () => { updateSize(); updateLabels(0); });
  video.addEventListener("loadeddata", () => updateLabels());
  video.addEventListener("play", followFrame);
  video.addEventListener("pause", () => { cancelFrame(); updateLabels(); });
  video.addEventListener("seeked", () => { cancelFrame(); updateLabels(); if (!video.paused) followFrame(); });
  video.addEventListener("timeupdate", () => { if (!video.requestVideoFrameCallback || video.paused) updateLabels(); });
  window.addEventListener("resize", updateSize);
  if (viewer.requestFullscreen && document.fullscreenEnabled) {
    fullscreen.hidden = false;
    video.controlsList?.add("nofullscreen");
    fullscreen.onclick = async () => {
      try {
        if (document.fullscreenElement === viewer) await document.exitFullscreen();
        else await viewer.requestFullscreen();
      } catch {
        fullscreen.focus();
      }
    };
    document.addEventListener("fullscreenchange", () => {
      const label = document.fullscreenElement === viewer ? "Exit fullscreen" : "Enter fullscreen";
      fullscreen.setAttribute("aria-label", label);
      fullscreen.title = label;
      updateSize();
    });
  }
  tabs($("codec-tabs"), list, (c) => c.title, (c) => {
    cancelFrame();
    selected = c;
    lastFrame = -1;
    loadVideo(video, c.video);
    video.removeAttribute("poster");
    updateLabels(0);
    $("codec-caption").textContent = `${c.title}: ${c.note}`;
    drawChart(c);
  });
  table($("codec-table"), "Mean visual tokens per frame on each clip",
    ["Clip", "Frames", "GOPs", "Dense", "Ours (merge)", "Reduction", "Patch selection", "Spatial coverage (ours / selection)"],
    list.map((c) => [c.title, c.frames, c.gops, c.dense, c.merge.toFixed(1), (c.dense / c.merge).toFixed(1) + "&times;",
      c.select.toFixed(1), `100% / ${(100 * c.select_coverage).toFixed(0)}%`]));
}

// ---- Transcript player shared by demos and data examples ----
function transcriptPlayer(video, list, entries) {
  list.innerHTML = entries.map((e, i) =>
    `<li class="${e.kind}" data-i="${i}" data-t="${e.t}" tabindex="0" role="button" aria-label="Seek to ${mmss(e.t)}: ${esc(e.text)}"><span class="t">${mmss(e.t)}</span><span>${e.who ? `<span class="who">${e.who}</span>` : ""}${esc(e.text)}</span></li>`
  ).join("");
  const items = [...list.children];
  items.forEach((li) => (li.onclick = () => { video.currentTime = Math.max(0, +li.dataset.t - 1.5); video.play().catch(() => {}); }));
  items.forEach((li) => (li.onkeydown = (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      li.click();
    }
  }));
  let last = -1;
  video.ontimeupdate = () => {
    const t = video.currentTime;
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
        list.scrollTop = li.offsetTop - list.offsetTop - list.clientHeight / 2 + li.clientHeight;
      }
      last = cur;
    }
  };
  items.forEach((li, i) => (li.dataset.show = entries[i].show));
  video.ontimeupdate();
}

function initDemos() {
  tabs($("demo-tabs"), D.demos, (d) => d.title, (d) => {
    const v = $("demo-video");
    loadVideo(v, d.video);
    const s = d.stats;
    $("demo-meta").innerHTML = `<b>${d.task}</b> &middot; ${d.source}`;
    $("demo-stats").innerHTML = [
      [mmss(s.seconds), "stream length"],
      [`${s.lag_median.toFixed(2)} s`, "median lag (p95 " + s.lag_p95.toFixed(2) + " s)"],
      [`${fmt(Math.round(s.vt_per_s))}`, `visual tok/s (dense ${fmt(s.dense_per_s)})`],
      [`${(s.final_ctx / 1000).toFixed(0)}K`, "final context tokens"],
    ].map(([v2, k]) => `<div class="stat"><div class="v">${v2}</div><div class="k">${k}</div></div>`).join("");
    const entries = [];
    d.user.forEach((u) => entries.push({ t: u.s, show: u.s, kind: "user", who: "User", text: u.text }));
    d.windows.filter((w) => w.text).forEach((w) =>
      entries.push({ t: w.s, show: w.s + 1 + w.lag, kind: "model", who: "", text: w.text }));
    entries.sort((a, b) => a.show - b.show || a.t - b.t);
    transcriptPlayer(v, $("demo-transcript"), entries);
  });
  table($("demo-table"), "Summary of all streaming demos (8 FPS, real-time replay)",
    ["Demo", "Task", "Length", "Responses", "Median lag", "p95 lag", "Visual tok/s", "Dense tok/s", "Final context"],
    D.demos.map((d) => {
      const s = d.stats;
      return [d.title, d.task, mmss(s.seconds), s.responses, s.lag_median.toFixed(2) + " s", s.lag_p95.toFixed(2) + " s",
        fmt(Math.round(s.vt_per_s)), fmt(s.dense_per_s), fmt(s.final_ctx)];
    }));
}

function initData() {
  const m = D.mixture;
  table($("mix-types"), "Samples by task type", ["Task", "Samples", "Share"],
    m.types.map((r) => [r.name, fmt(r.samples), r.pct.toFixed(1) + "%"]).concat([["<b>Total</b>", `<b>${fmt(m.total_samples)}</b>`, "100%"]]));
  table($("mix-sources"), "Unique video time by source", ["Source", "Hours", "Share"],
    m.sources.map((r) => [r.name, fmt(Math.round(r.hours)), r.pct.toFixed(1) + "%"]).concat([["<b>Total</b>", `<b>${fmt(Math.round(m.total_hours))}</b>`, "100%"]]));
  tabs($("data-tabs"), D.examples, (e) => e.category, (e) => {
    const v = $("data-video");
    loadVideo(v, e.web);
    $("data-meta").innerHTML = `<b>${e.category}</b> &middot; source: ${e.source} &middot; ${mmss(e.duration)} video`;
    const entries = e.segments.filter((s) => s.text.trim()).map((s) => ({
      t: s.time, show: s.time, kind: s.role === "user" ? "user" : "model", who: s.role === "user" ? "User" : "Assistant", text: s.text,
    }));
    transcriptPlayer(v, $("data-transcript"), entries);
  });
}

initCodec();
initDemos();
initData();
