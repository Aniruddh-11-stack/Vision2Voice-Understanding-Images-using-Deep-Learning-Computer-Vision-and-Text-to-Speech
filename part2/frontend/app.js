"use strict";
// Vision2Voice Part 2 front end.
// Live mode streams mic (PCM16 @16 kHz) + camera (JPEG @1 fps) to /ws/live and plays Gemini's PCM16 @24 kHz.
// Offline mode records one question, posts it with the current frame to /api/offline/ask, plays the WAV reply.

const $ = (id) => document.getElementById(id);
const LANG_NAMES = { "en-us": "English (US)", "en-gb": "English (UK)", "en-in": "English (India)", hi: "हिन्दी Hindi",
  mr: "मराठी Marathi", ta: "தமிழ் Tamil", te: "తెలుగు Telugu", bn: "বাংলা Bengali", gu: "ગુજરાતી Gujarati",
  kn: "ಕನ್ನಡ Kannada", es: "Español", fr: "Français", de: "Deutsch" };
const PROVIDER_NAMES = { azure: "Azure OpenAI", openai: "OpenAI", gemini: "Gemini" };
const AGENT_ICON = '<svg viewBox="0 0 24 24"><path d="M3 12c2.5-4 5.5-6 9-6s6.5 2 9 6c-2.5 4-5.5 6-9 6s-6.5-2-9-6z"/><circle cx="12" cy="12" r="2.5"/></svg>';

const S = { mode: "live", health: null, camStream: null, facing: "environment", still: null,
  ws: null, mic: null, frameTimer: null, playCtx: null, analyser: null, playAt: 0, sources: [],
  bubble: { user: null, model: null }, connecting: false,
  recording: false, chunks: [], sessionId: crypto.randomUUID(), busy: false, audioEl: null,
  micLevel: 0, speaking: false };

// ---------- conversation log ----------
function hideWelcome() { $("welcome")?.remove(); }
function addMsg(role, text = "", meta = null) {
  hideWelcome();
  const el = document.createElement("div");
  el.className = `msg ${role}`;
  if (role === "model") el.innerHTML = `<div class="avatar">${AGENT_ICON}</div>`;
  const col = document.createElement("div");
  const b = document.createElement("div");
  b.className = "bubble";
  b.textContent = text;
  col.appendChild(b);
  if (meta) {
    const m = document.createElement("div");
    m.className = "meta";
    m.innerHTML = meta.map((x) => `<span>${x}</span>`).join("");
    col.appendChild(m);
  }
  if (role === "user" || role === "model") el.appendChild(col); else el.textContent = text;
  $("log").appendChild(el);
  $("log").scrollTop = $("log").scrollHeight;
  return b;
}
const sys = (t) => addMsg("sys", t);
const err = (t) => addMsg("err", t);
function typing() {
  hideWelcome();
  const el = document.createElement("div");
  el.className = "msg model typing";
  el.innerHTML = `<div class="avatar">${AGENT_ICON}</div><div class="bubble"><i></i><i></i><i></i></div>`;
  $("log").appendChild(el);
  $("log").scrollTop = $("log").scrollHeight;
  return el;
}
function appendTo(role, text) {           // Live transcripts arrive in pieces: grow the current bubble
  if (!S.bubble[role]) S.bubble[role] = addMsg(role, "");
  S.bubble[role].textContent += text;
  $("log").scrollTop = $("log").scrollHeight;
}

// ---------- state -> UI ----------
function orbState() {
  if (S.mode === "live") {
    if (S.connecting) return "connecting";
    if (!S.ws) return "idle";
    return S.speaking ? "speaking" : "listening";
  }
  if (S.recording) return "listening";
  if (S.busy) return "thinking";
  return S.speaking ? "speaking" : "idle";
}
const LABELS = {
  live: { idle: "Start conversation", connecting: "Connecting…", listening: "Listening… tap to end", speaking: "Speaking… just talk to interrupt" },
  offline: { idle: "Hold to talk", listening: "Listening… release to ask", thinking: "Thinking on your GPU…", speaking: "Speaking…" },
};

function render() {
  const h = S.health, st = orbState();
  for (const b of document.querySelectorAll(".seg button")) b.setAttribute("aria-selected", b.dataset.mode === S.mode);
  const orb = $("mainBtn");
  orb.dataset.state = st;
  $("orbLabel").textContent = LABELS[S.mode][st] || LABELS[S.mode].idle;
  orb.setAttribute("aria-label", $("orbLabel").textContent);

  if (S.mode === "live") {
    const ok = !!h?.live?.available;
    orb.disabled = !ok && !S.ws;
    $("hint").textContent = ok ? "Real-time voice and camera. You can interrupt any time." : "Needs Azure OpenAI (or OpenAI) Realtime keys in part2\\.env. Offline mode works without them.";
    const lv = h?.live || {};
    $("modeNote").innerHTML = `<svg viewBox="0 0 24 24"><path d="M13 2 4 14h7l-1 8 9-12h-7z"/></svg>` + (lv.provider === "gemini"
      ? `Live sends your voice and one camera frame per second to Gemini (${lv.model}).`
      : `Live sends your voice to ${PROVIDER_NAMES[lv.provider] || "Azure OpenAI"} Realtime${lv.model ? ` (${lv.model})` : ""}, plus a camera snapshot each time you start speaking.`);
  } else {
    const o = h?.offline?.status;
    orb.disabled = (o !== "ready" && o !== "not loaded") || S.busy;
    $("hint").textContent = o === "error" ? `Offline models failed: ${h.offline.error}`
      : o === "loading" ? "Loading the models onto the GPU…"
      : "Click or hold, or hold Space. Ask follow-ups — it remembers the conversation.";
    $("modeNote").innerHTML = `<svg viewBox="0 0 24 24"><rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/></svg>Offline runs Whisper, Qwen3-VL and Kokoro on ${h?.offline?.device || "this computer"}. Nothing leaves your machine.`;
  }
  $("stage").classList.toggle("live", S.mode === "live" && !!S.ws);
  $("stage").classList.toggle("has-media", !!(S.camStream || S.still));
}

function setPill(id, cls, text) { const p = $(id); p.className = `pill ${cls}`; p.querySelector("span").textContent = text; }
function fillLanguages() {
  const list = S.mode === "live" ? (S.health?.live_languages || ["en-us"]) : (S.health?.offline_languages || ["en-us"]);
  const prev = $("lang").value;
  $("lang").innerHTML = list.map((c) => `<option value="${c}">${LANG_NAMES[c] || c}</option>`).join("");
  if (list.includes(prev)) $("lang").value = prev;
}

async function pollHealth() {
  try {
    S.health = await (await fetch("/api/health")).json();
    const h = S.health, o = h.offline.status;
    setPill("pillLive", h.live.available ? "ok" : "bad", h.live.available ? `Live: ${PROVIDER_NAMES[h.live.provider]}` : "Live: no API key");
    document.querySelector(".seg button[data-mode=live] small").textContent = PROVIDER_NAMES[h.live.provider] || "Azure OpenAI";
    setPill("pillOffline", o === "ready" ? "ok" : o === "error" ? "bad" : o === "loading" ? "warn" : "",
      o === "ready" ? "GPU ready" : o === "loading" ? "GPU loading" : o === "error" ? "GPU error" : "GPU on demand");
  } catch { setPill("pillLive", "bad", "Server offline"); setPill("pillOffline", "bad", "Server offline"); }
  fillLanguages();
  render();
  if (S.health?.offline?.status === "loading") setTimeout(pollHealth, 3000);
}

// ---------- voice level animation ----------
function levelLoop() {
  let lvl = S.micLevel;
  if (S.analyser) {
    const a = new Uint8Array(S.analyser.fftSize);
    S.analyser.getByteTimeDomainData(a);
    let sum = 0; for (const v of a) sum += ((v - 128) / 128) ** 2;
    const out = Math.sqrt(sum / a.length);
    if (out > 0.01) lvl = Math.max(lvl, out * 3);
  }
  const playing = S.sources.length > 0 || (S.audioEl && !S.audioEl.paused);
  if (playing !== S.speaking) { S.speaking = playing; render(); }
  document.documentElement.style.setProperty("--level", Math.min(1, lvl * 2.2).toFixed(3));
  S.micLevel *= 0.85;
  requestAnimationFrame(levelLoop);
}

// ---------- camera / image ----------
async function startCamera() {
  stopCamera(false);
  S.camStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: S.facing, width: 1280, height: 720 } });
  $("video").srcObject = S.camStream;
  await $("video").play();
  $("video").hidden = false; $("still").hidden = true; $("placeholder").hidden = true;
  S.still = null;
  $("camBtn").classList.add("on"); $("camBtn").setAttribute("aria-label", "Turn off camera"); $("flipBtn").hidden = false;
  render();
}
function stopCamera(showEmpty = true) {
  S.camStream?.getTracks().forEach((t) => t.stop());
  S.camStream = null; $("video").hidden = true;
  $("camBtn").classList.remove("on"); $("camBtn").setAttribute("aria-label", "Turn on camera"); $("flipBtn").hidden = true;
  if (showEmpty && !S.still) $("placeholder").hidden = false;
  render();
}
function toggleCamera() { return S.camStream ? stopCamera() : startCamera().catch((e) => err(`Camera unavailable: ${e.message}`)); }
function setStill(file) {
  stopCamera(false);
  $("still").src = URL.createObjectURL(file);
  $("still").hidden = false; $("placeholder").hidden = true;
  S.still = $("still");
  $("still").onload = () => { if (S.ws) sendFrame(); };
  render();
}
function grabFrame(maxSide = 768) {
  const src = S.camStream ? $("video") : S.still;
  if (!src) return Promise.resolve(null);
  const w = src.videoWidth || src.naturalWidth, h = src.videoHeight || src.naturalHeight;
  if (!w || !h) return Promise.resolve(null);
  const k = Math.min(1, maxSide / Math.max(w, h));
  const c = document.createElement("canvas");
  c.width = Math.round(w * k); c.height = Math.round(h * k);
  c.getContext("2d").drawImage(src, 0, 0, c.width, c.height);
  return new Promise((res) => c.toBlob(res, "image/jpeg", 0.8));
}
const blobToB64 = (b) => new Promise((res) => { const r = new FileReader(); r.onload = () => res(r.result.split(",")[1]); r.readAsDataURL(b); });

// ---------- microphone (AudioWorklet -> PCM16 at 16 or 24 kHz + level) ----------
const WORKLET = `
class Pcm extends AudioWorkletProcessor {
  constructor(o) { super(); this.buf = new Int16Array(o.processorOptions.chunk); this.n = 0; this.sq = 0; }   // 100 ms chunks
  process(inputs) {
    const ch = inputs[0][0];
    if (ch) for (let i = 0; i < ch.length; i++) {
      const s = Math.max(-1, Math.min(1, ch[i]));
      this.sq += s * s;
      this.buf[this.n++] = s < 0 ? s * 0x8000 : s * 0x7fff;
      if (this.n === this.buf.length) {
        this.port.postMessage({ pcm: this.buf.buffer.slice(0), rms: Math.sqrt(this.sq / this.n) });
        this.n = 0; this.sq = 0;
      }
    }
    return true;
  }
}
registerProcessor("pcm16", Pcm);`;

async function openMic(onChunk, rate = 16000) {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
  const ctx = new AudioContext({ sampleRate: rate });   // the browser resamples the mic
  await ctx.audioWorklet.addModule(URL.createObjectURL(new Blob([WORKLET], { type: "text/javascript" })));
  const node = new AudioWorkletNode(ctx, "pcm16", { processorOptions: { chunk: rate / 10 } });
  node.port.onmessage = (e) => { S.micLevel = Math.max(S.micLevel, e.data.rms * 4); onChunk(e.data.pcm); };
  ctx.createMediaStreamSource(stream).connect(node);
  return { close: () => { stream.getTracks().forEach((t) => t.stop()); ctx.close(); } };
}

// ---------- live mode ----------
function playbackCtx() {
  if (!S.playCtx) {
    S.playCtx = new AudioContext({ sampleRate: 24000 });
    S.analyser = S.playCtx.createAnalyser(); S.analyser.fftSize = 512;
    S.analyser.connect(S.playCtx.destination);
    S.playAt = 0;
  }
  return S.playCtx;
}
function playPcm24(buf) {
  const ctx = playbackCtx();
  const i16 = new Int16Array(buf), f = new Float32Array(i16.length);
  for (let i = 0; i < i16.length; i++) f[i] = i16[i] / 32768;
  const ab = ctx.createBuffer(1, f.length, 24000);
  ab.copyToChannel(f, 0);
  const src = ctx.createBufferSource();
  src.buffer = ab; src.connect(S.analyser);
  S.playAt = Math.max(S.playAt, ctx.currentTime + 0.03);
  src.start(S.playAt); S.playAt += ab.duration;
  S.sources.push(src);
  src.onended = () => { S.sources = S.sources.filter((s) => s !== src); };
}
function stopPlayback() { S.sources.forEach((s) => { try { s.stop(); } catch {} }); S.sources = []; S.playAt = 0; }

let frameTagTimer;
async function sendFrame() {
  if (!S.ws || S.ws.readyState !== 1) return;
  const b = await grabFrame();
  if (!b) return;
  S.ws.send(JSON.stringify({ type: "image", data: await blobToB64(b) }));
  if (S.health?.live?.provider === "gemini") flashFrameTag("frame sent");   // Gemini streams every frame
}
function flashFrameTag(text) {
  $("frameTag").textContent = text; $("frameTag").hidden = false; $("frameTag").style.opacity = 1;
  clearTimeout(frameTagTimer); frameTagTimer = setTimeout(() => ($("frameTag").style.opacity = 0), 700);
}

function startLive() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/live?lang=${encodeURIComponent($("lang").value)}`);
  ws.binaryType = "arraybuffer";
  S.ws = ws; S.connecting = true; render();
  playbackCtx().resume();
  ws.onmessage = (e) => {
    if (typeof e.data !== "string") { playPcm24(e.data); return; }
    const m = JSON.parse(e.data);
    if (m.type === "ready") {
      S.connecting = false; $("liveBadge").hidden = false; render();
      sys(`Connected to ${m.model}. Start talking.`); sendFrame();
      openMic((pcm) => { if (ws.readyState === 1) ws.send(pcm); }, m.input_rate || 16000)
        .then((mic) => { if (S.ws === ws) S.mic = mic; else mic.close(); })
        .catch((e) => { err(`Microphone unavailable: ${e.message}`); stopLive(); });
      S.frameTimer = setInterval(() => { if (S.camStream) sendFrame(); }, 1000);
    } else if (m.type === "resumed") sys("Reconnected — the conversation continues.");
    else if (m.type === "transcript") { if (m.role === "user") S.bubble.model = null; else S.bubble.user = null; appendTo(m.role, m.text); }
    else if (m.type === "interrupted") { stopPlayback(); S.bubble.model = null; }
    else if (m.type === "turn_complete") S.bubble = { user: null, model: null };
    else if (m.type === "frame_used") flashFrameTag("snapshot sent");
    else if (m.type === "error") err(m.message);
  };
  ws.onclose = () => { if (S.ws === ws) stopLive(true); };
}
function stopLive(remoteClosed = false) {
  clearInterval(S.frameTimer); S.frameTimer = null;
  S.mic?.close(); S.mic = null;
  if (S.ws && !remoteClosed) S.ws.close();
  const was = !!S.ws;
  S.ws = null; S.connecting = false; stopPlayback();
  $("liveBadge").hidden = true;
  if (was) sys("Conversation ended.");
  render();
}
function sendLiveText(t) {
  if (!S.ws || S.ws.readyState !== 1) return sys("Start the conversation first.");
  S.bubble.model = null;
  addMsg("user", t);
  S.ws.send(JSON.stringify({ type: "text", text: t }));
}

// ---------- offline mode ----------
function wavFromPcm16(chunks, rate = 16000) {
  const len = chunks.reduce((a, c) => a + c.byteLength, 0);
  const buf = new ArrayBuffer(44 + len), v = new DataView(buf);
  const w = (o, s) => [...s].forEach((ch, i) => v.setUint8(o + i, ch.charCodeAt(0)));
  w(0, "RIFF"); v.setUint32(4, 36 + len, true); w(8, "WAVE"); w(12, "fmt "); v.setUint32(16, 16, true);
  v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, rate, true); v.setUint32(28, rate * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true); w(36, "data"); v.setUint32(40, len, true);
  let o = 44; for (const c of chunks) { new Uint8Array(buf, o, c.byteLength).set(new Uint8Array(c)); o += c.byteLength; }
  return new Blob([buf], { type: "audio/wav" });
}
async function startRecording() {
  if (S.recording || S.busy) return;
  S.audioEl?.pause();
  S.chunks = [];
  try { S.mic = await openMic((pcm) => S.chunks.push(pcm)); }
  catch (e) { err(`Microphone unavailable: ${e.message}`); return; }
  S.recording = true; render();
}
async function stopRecording() {
  if (!S.recording) return;
  S.recording = false; S.mic?.close(); S.mic = null; render();
  if (S.chunks.length * 0.1 < 0.4) { sys("That was too short — hold while you speak."); return; }
  await askOffline({ audio: wavFromPcm16(S.chunks) });
}
async function askOffline({ audio = null, text = "" }) {
  S.busy = true; render();
  const fd = new FormData();
  fd.append("session_id", S.sessionId);
  fd.append("lang", $("lang").value);
  if (text) fd.append("text", text);
  if (audio) fd.append("audio", audio, "question.wav");
  const frame = await grabFrame();
  if (frame) fd.append("image", frame, "frame.jpg");
  const q = addMsg("user", text || "🎙 …");
  const t0 = performance.now();
  const dots = typing();
  try {
    const r = await fetch("/api/offline/ask", { method: "POST", body: fd });
    const j = await r.json();
    dots.remove();
    if (!r.ok) throw new Error(j.detail || r.statusText);
    q.textContent = j.question || (frame ? "(about the image)" : "");
    const t = j.timings_ms, meta = [];
    if (t.stt_ms) meta.push(`hearing ${(t.stt_ms / 1000).toFixed(1)}s`);
    meta.push(`seeing + thinking ${(t.vlm_ms / 1000).toFixed(1)}s`);
    if (t.translate_ms) meta.push(`translating ${(t.translate_ms / 1000).toFixed(1)}s`);
    if (t.tts_ms) meta.push(`voice ${(t.tts_ms / 1000).toFixed(1)}s`);
    meta.push(`total ${((performance.now() - t0) / 1000).toFixed(1)}s`);
    addMsg("model", j.reply, meta);
    if (j.audio_base64) {
      S.audioEl = new Audio(`data:${j.audio_mime};base64,${j.audio_base64}`);
      S.audioEl.onended = render; S.audioEl.play();
    }
  } catch (e) { dots.remove(); err(e.message); }
  S.busy = false;
  if (S.health?.offline?.status === "not loaded") pollHealth();
  render();
}

// ---------- wiring ----------
for (const b of document.querySelectorAll(".seg button")) b.onclick = () => {
  if (b.dataset.mode === S.mode) return;
  if (S.ws) stopLive();
  if (S.recording) stopRecording();
  S.mode = b.dataset.mode; fillLanguages(); render();
};
$("camBtn").onclick = toggleCamera;
$("camBtnEmpty").onclick = toggleCamera;
$("flipBtn").onclick = () => { S.facing = S.facing === "user" ? "environment" : "user"; startCamera(); };
for (const id of ["file", "fileEmpty"]) $(id).onchange = (e) => { if (e.target.files[0]) setStill(e.target.files[0]); e.target.value = ""; };
$("stage").ondragover = (e) => { e.preventDefault(); $("stage").classList.add("drag"); };
$("stage").ondragleave = () => $("stage").classList.remove("drag");
$("stage").ondrop = (e) => { e.preventDefault(); $("stage").classList.remove("drag"); const f = e.dataTransfer.files[0]; if (f?.type.startsWith("image/")) setStill(f); };
$("lang").onchange = () => { if (S.ws) { stopLive(); startLive(); } };
$("newChat").onclick = () => {
  if (S.ws) stopLive();
  if (S.mode === "offline") { const fd = new FormData(); fd.append("session_id", S.sessionId); fetch("/api/offline/reset", { method: "POST", body: fd }); }
  S.sessionId = crypto.randomUUID();
  $("log").innerHTML = "";
  sys("New conversation.");
};

// Orb: click toggles; touch/pen hold-to-talk in offline mode.
$("mainBtn").addEventListener("click", (e) => {
  if (S.mode === "live") return S.ws ? stopLive() : startLive();
  if (e.pointerType && e.pointerType !== "mouse") return;
  return S.recording ? stopRecording() : startRecording();
});
$("mainBtn").addEventListener("pointerdown", (e) => { if (S.mode === "offline" && e.pointerType !== "mouse") startRecording(); });
$("mainBtn").addEventListener("pointerup", (e) => { if (S.mode === "offline" && e.pointerType !== "mouse") stopRecording(); });
const typingInField = () => document.activeElement === $("textIn");
document.addEventListener("keydown", (e) => { if (e.code === "Space" && S.mode === "offline" && !typingInField() && !e.repeat) { e.preventDefault(); startRecording(); } });
document.addEventListener("keyup", (e) => { if (e.code === "Space" && S.mode === "offline" && !typingInField()) { e.preventDefault(); stopRecording(); } });

function submitText(t) {
  t = t.trim(); if (!t) return;
  if (S.mode === "live") sendLiveText(t); else askOffline({ text: t });
}
$("textForm").onsubmit = (e) => { e.preventDefault(); submitText($("textIn").value); $("textIn").value = ""; };
$("chips").onclick = (e) => { if (e.target.classList.contains("chip")) submitText(e.target.textContent); };

pollHealth();
requestAnimationFrame(levelLoop);
