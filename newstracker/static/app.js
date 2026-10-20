"use strict";

const $ = (s) => document.querySelector(s);
const state = { sessions: [], current: null, lastId: 0, es: null, follow: true, chats: {} };

// ---------- helpers ----------
const esc = (s) => s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fmtTs = (sec) => {
  const s = Math.floor(sec);
  return [Math.floor(s / 3600), Math.floor((s % 3600) / 60), s % 60].map((n) => String(n).padStart(2, "0")).join(":");
};
const toSec = (ts) => ts.split(":").reduce((a, n) => a * 60 + Number(n), 0);

async function api(path, opts = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || `HTTP ${res.status}`);
  return body;
}

// Minimal, safe markdown: escape first, then bold, bullets, paragraphs, [hh:mm:ss] citations.
function renderAnswer(text) {
  const lines = esc(text).split("\n");
  let html = "", inList = false;
  for (const raw of lines) {
    const line = raw.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
    const m = line.match(/^\s*[-*•]\s+(.*)/);
    if (m) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${m[1]}</li>`;
    } else {
      if (inList) { html += "</ul>"; inList = false; }
      if (line.trim()) html += `<p>${line}</p>`;
    }
  }
  if (inList) html += "</ul>";
  return html.replace(/\[(\d{1,2}:\d{2}(?::\d{2})?)\]/g, (_, ts) => {
    const parts = ts.split(":");
    const full = parts.length === 2 ? `00:${ts}` : ts;
    return `<span class="cite" data-t="${toSec(full)}">${full}</span>`;
  });
}

// ---------- sessions ----------
async function loadSessions() {
  state.sessions = await api("/api/sessions");
  const ul = $("#session-list");
  ul.innerHTML = "";
  if (!state.sessions.length) ul.innerHTML = '<li class="muted small">No sessions yet</li>';
  for (const s of state.sessions) {
    const li = document.createElement("li");
    li.className = s.id === state.current ? "active" : "";
    li.innerHTML = `<span class="name">${esc(s.title || s.source)}</span>
      <span class="badge ${s.status}">${s.is_live && s.status === "running" ? "live" : s.status}</span>`;
    li.onclick = () => openSession(s.id);
    ul.appendChild(li);
  }
}

function currentSession() { return state.sessions.find((s) => s.id === state.current); }

function renderHeader() {
  const s = currentSession();
  if (!s) return;
  $("#title").textContent = s.title || s.source;
  const started = new Date(s.started_at * 1000).toLocaleString();
  $("#meta").innerHTML = `<span class="badge ${s.status}">${s.is_live && s.status === "running" ? "live" : s.status}</span>
    &nbsp;· started ${esc(started)} ${s.status === "running" ? '&nbsp;· <a href="#" id="stop">stop</a>' : ""}`;
  const stop = $("#stop");
  if (stop) stop.onclick = async (e) => { e.preventDefault(); await api(`/api/sessions/${s.id}/stop`, { method: "POST" }); };
  document.querySelectorAll(".error-box").forEach((n) => n.remove());
  if (s.status === "error" && s.error) {
    const box = document.createElement("div");
    box.className = "error-box";
    box.textContent = s.error;
    $("#segments").before(box);
  }
}

async function openSession(id) {
  if (state.es) state.es.close();
  state.current = id;
  state.lastId = 0;
  state.follow = true;
  $("#segments").innerHTML = "";
  await loadSessions();
  renderHeader();
  renderChat();
  const segs = await api(`/api/sessions/${id}/segments`);
  if (!segs.length) $("#segments").innerHTML = '<div class="empty">Waiting for speech… the first lines appear after ~15 seconds.</div>';
  segs.forEach(addSegment);
  scrollToLive(false);

  state.es = new EventSource(`/api/sessions/${id}/events`);
  state.es.onmessage = (e) => {
    const ev = JSON.parse(e.data);
    if (ev.type === "segment") {
      addSegment(ev);
      if (state.follow) scrollToLive(true);
    } else {
      loadSessions().then(renderHeader);
    }
  };
}

// ---------- transcript ----------
function addSegment(seg) {
  if (seg.id <= state.lastId) return;
  state.lastId = seg.id;
  const box = $("#segments");
  box.querySelector(".empty")?.remove();
  const div = document.createElement("div");
  div.className = "seg";
  div.dataset.t = seg.t_start;
  div.dataset.text = seg.text;
  div.innerHTML = `<span class="ts">${fmtTs(seg.t_start)}</span><span class="tx">${highlight(seg.text)}</span>`;
  box.appendChild(div);
}

function highlight(text) {
  const q = $("#filter").value.trim();
  if (!q) return esc(text);
  const re = new RegExp(`(${q.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")})`, "gi");
  return esc(text).replace(re, "<mark>$1</mark>");
}

$("#filter").addEventListener("input", () => {
  const q = $("#filter").value.trim().toLowerCase();
  document.querySelectorAll(".seg").forEach((el) => {
    el.classList.toggle("hidden", !!q && !el.dataset.text.toLowerCase().includes(q));
    el.querySelector(".tx").innerHTML = highlight(el.dataset.text);
  });
});

function scrollToLive(smooth) {
  const box = $("#segments");
  box.style.scrollBehavior = smooth ? "smooth" : "auto";
  box.scrollTop = box.scrollHeight;
}

$("#segments").addEventListener("scroll", () => {
  const box = $("#segments");
  state.follow = box.scrollHeight - box.scrollTop - box.clientHeight < 60;
  $("#jump").classList.toggle("hidden", state.follow);
});
$("#jump").onclick = () => { state.follow = true; scrollToLive(true); };

function seek(t) {
  const segs = [...document.querySelectorAll(".seg")];
  if (!segs.length) return;
  let best = segs[0];
  for (const el of segs) if (Number(el.dataset.t) <= t + 0.5) best = el;
  state.follow = false;
  best.scrollIntoView({ behavior: "smooth", block: "center" });
  best.classList.remove("flash");
  void best.offsetWidth;
  best.classList.add("flash");
  setTimeout(() => best.classList.remove("flash"), 1600);
}

// ---------- chat ----------
function renderChat() {
  const box = $("#messages");
  box.innerHTML = "";
  for (const m of state.chats[state.current] || []) {
    const div = document.createElement("div");
    div.className = `msg ${m.role}${m.thinking ? " thinking" : ""}`;
    div.innerHTML = m.role === "user" ? esc(m.text) : m.html;
    box.appendChild(div);
  }
  if (!box.children.length) box.innerHTML = '<div class="muted small">Answers cite timestamps; click one to jump to that moment in the transcript.</div>';
  box.scrollTop = box.scrollHeight;
}

async function ask(question) {
  if (!state.current) return alert("Start or select a session first.");
  const id = state.current;
  const chat = (state.chats[id] ||= []);
  chat.push({ role: "user", text: question });
  const pending = { role: "bot", thinking: true, html: "Reading the transcript…" };
  chat.push(pending);
  renderChat();
  try {
    const r = await api(`/api/sessions/${id}/ask`, { method: "POST", body: JSON.stringify({ question }) });
    pending.html = renderAnswer(r.answer) +
      `<div class="foot">${r.segments_used} segments · ${r.full_transcript ? "full transcript" : "search + last 15 min"}</div>`;
  } catch (e) {
    pending.html = `<span style="color:#ffb3bb">${esc(e.message)}</span>`;
  }
  pending.thinking = false;
  if (state.current === id) renderChat();
}

$("#messages").addEventListener("click", (e) => {
  const c = e.target.closest(".cite");
  if (c) seek(Number(c.dataset.t));
});
$("#segments").addEventListener("click", (e) => {
  const ts = e.target.closest(".ts");
  if (ts) navigator.clipboard?.writeText(ts.textContent);
});
document.querySelectorAll(".chips button").forEach((b) => (b.onclick = () => ask(b.dataset.q)));
$("#ask-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const q = $("#question").value.trim();
  if (q) { $("#question").value = ""; ask(q); }
});

// ---------- start ----------
$("#start-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const btn = e.submitter;
  btn.disabled = true;
  try {
    const s = await api("/api/sessions", {
      method: "POST",
      body: JSON.stringify({ source: $("#source").value.trim(), pace_realtime: $("#pace").checked }),
    });
    $("#source").value = "";
    await openSession(s.id);
  } catch (err) {
    alert(err.message);
  } finally {
    btn.disabled = false;
  }
});

// ---------- boot ----------
async function loadHealth() {
  const h = await api("/api/health");
  $("#health").textContent = `Whisper ${h.whisper_model}${h.whisper_device ? " · " + h.whisper_device : ""} · ` +
    (h.gemini_configured ? `Gemini ${h.gemini_model}` : "⚠ GEMINI_API_KEY not set");
}

(async () => {
  await loadHealth();
  await loadSessions();
  if (state.sessions.length) openSession(state.sessions[0].id);
  setInterval(() => { loadSessions(); loadHealth(); }, 10000);
})();
