// Camera environment replay (thesis Ch. 5, specs.md §6): the true motion next to the 96 × 96 frame
// the agent receives. Replays stored trajectories of the trained agents; plays on entry, no controls.
// State: { id, file, noisy, view }  noisy = show the frames with the measurement noise the agent saw;
// view: false = only the position over time, without the frame.
// Optional: color and label of the run, and ghosts: [{ file, color, label }] = earlier runs drawn faintly for comparison.

import { presence, tw } from "../stage.js";
import { frame, decode, isVisible } from "../camera.js";

const gsap = window.gsap;
const SPEED = 4, REPEAT = 30, DT = 0.01, SPAN = 12, HORIZON = 20;
const INK = "#0B2A3F", MUTED = "#5B7183", LINE = "#DCE8EC", TUHH = "#00768A", BUOY = "#F2A33A";

export function replayActor(root, base = "data/camera/") {
  const el = document.createElement("div");
  el.className = "layer replay";
  el.innerHTML = `
    <figure class="pane track"><canvas width="2108" height="1220"></canvas><figcaption>Position over time</figcaption></figure>
    <figure class="pane view"><canvas width="96" height="96"></canvas><figcaption>What the agent sees</figcaption></figure>`;
  root.appendChild(el);
  const [cTrack, cView] = el.querySelectorAll("canvas");
  const caption = el.querySelector(".view figcaption"), view = el.querySelector(".view");
  const cache = new Map();
  const load = (file) => {
    if (!cache.has(file)) cache.set(file, fetch(base + file).then((r) => r.json()).then((run) => ({
      ...run, framesArr: run.frames ? run.frames.map((f) => decode(f, Uint8Array)) : null })));
    return cache.get(file);
  };
  let id = null, tween = null;

  function drawView(gray) {
    const g = cView.getContext("2d"), img = g.createImageData(96, 96);
    for (let i = 0; i < gray.length; i++) { img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = gray[i]; img.data[4 * i + 3] = 255; }
    g.putImageData(img, 0, 0);
  }

  function drawTrack(run, i, color = TUHH, label = "", ghosts = []) {
    const g = cTrack.getContext("2d"), W = cTrack.width, H = cTrack.height;
    const m = { l: 160, r: 50, t: 48, b: 104 };
    const x = (s) => m.l + (s / HORIZON) * (W - m.l - m.r);
    const y = (p) => m.t + (1 - (p + 16) / 32) * (H - m.t - m.b);
    g.clearRect(0, 0, W, H);
    g.font = "46px Poppins"; g.fillStyle = MUTED; g.textBaseline = "middle";
    // The camera sees ±12 m; outside is out of view.
    g.fillStyle = "#F5FAFB"; g.fillRect(x(0), y(SPAN), x(HORIZON) - x(0), y(-SPAN) - y(SPAN));
    g.strokeStyle = LINE; g.lineWidth = 3;
    for (const p of [-12, 0, 12]) {
      g.beginPath(); g.moveTo(x(0), y(p)); g.lineTo(x(HORIZON), y(p)); g.stroke();
      g.fillStyle = MUTED; g.textAlign = "right"; g.fillText(`${p} m`, m.l - 22, y(p));
    }
    g.textAlign = "center";
    for (const s of [0, 5, 10, 15, 20]) g.fillText(`${s} s`, x(s), H - m.b + 54);
    // Earlier runs, complete and faint; a legend names every run in its colour.
    const clip = (v) => Math.max(-16, Math.min(16, v));
    g.lineWidth = 8; g.lineJoin = "round";
    for (const gh of ghosts) {
      g.globalAlpha = 0.5; g.strokeStyle = gh.color; g.beginPath();
      gh.run.p_fine.forEach((v, k) => { if (k % 2 && k !== gh.run.p_fine.length - 1) return; k ? g.lineTo(x(k * DT), y(clip(v))) : g.moveTo(x(0), y(clip(v))); });
      g.stroke(); g.globalAlpha = 1;
    }
    if (label) {
      g.textAlign = "left"; g.font = "600 46px Poppins";
      let lx = x(0);
      for (const it of [...ghosts, { color, label }]) {
        g.fillStyle = it.color; g.globalAlpha = ghosts.includes(it) ? 0.75 : 1;
        g.fillText(it.label, lx, m.t + 40); lx += g.measureText(it.label).width + 60;
      }
      g.globalAlpha = 1; g.font = "46px Poppins";
    }
    g.strokeStyle = color; g.beginPath();
    const p = run.p_fine;
    for (let k = 0; k <= i; k += 2) { const yy = y(Math.max(-16, Math.min(16, p[k]))); k ? g.lineTo(x(k * DT), yy) : g.moveTo(x(0), yy); }
    g.lineTo(x(i * DT), y(Math.max(-16, Math.min(16, p[i]))));
    g.stroke();
    const exited = run.exit_step && i >= run.exit_step * REPEAT - 1;
    g.fillStyle = exited ? BUOY : label ? color : INK;
    g.beginPath(); g.arc(x(i * DT), y(Math.max(-16, Math.min(16, p[i]))), 19, 0, 7); g.fill();
    if (exited) { g.fillStyle = "#9A5A0B"; g.textAlign = "left"; g.fillText(`left the view after ${(run.exit_step * REPEAT * DT).toFixed(1)} s`, x(0) + 24, y(-14)); }
  }

  async function start(state, ctx) {
    const run = await load(state.file);
    const ghosts = await Promise.all((state.ghosts || []).map(async (gh) => ({ ...gh, run: await load(gh.file) })));
    if (state.id !== id) return;
    const last = run.p_fine.length - 1;
    caption.textContent = state.noisy ? "What the agent sees, with measurement noise" : "What the agent sees";
    const at = (i) => {
      i = Math.round(i);
      const k = Math.min(Math.floor(i / REPEAT), run.x.length - 1), pos = run.x[k][0];
      drawTrack(run, i, state.color, state.label, ghosts);
      drawView(state.noisy && run.framesArr ? run.framesArr[k] : frame(isVisible(pos) ? pos : NaN));
    };
    const prog = { i: 0 };
    tween?.kill();
    // Stepping back shows the end of the episode instead of playing it again.
    const play = ctx.animate && ctx.dir > 0;
    at(play ? 0 : last);
    if (play) tween = gsap.to(prog, { i: last, duration: (last * DT) / SPEED, delay: 0.9, ease: "none", onUpdate: () => at(prog.i) });
  }

  return {
    to(state, ctx) {
      presence(el, !!state, ctx);
      if (!state) { tween?.kill(); id = null; return; }
      tw(view, { autoAlpha: state.view === false ? 0 : 1 }, ctx, { duration: 0.5 });
      if (state.id === id && ctx.animate) return;
      id = state.id;
      start(state, ctx);
    },
  };
}
