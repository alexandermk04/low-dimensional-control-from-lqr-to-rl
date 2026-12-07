// Scripted simulation of the double integrator (specs.md §6): planned, repeatable runs from the
// same initial state and with fixed noise draws, drawn as the mass on its rail and a signal over time.
// A run is either simulated here (base inflation, illustrative) or replays a stored trajectory.
// State: {
//   id, runs: [{ id, label, color, K, channel, level }        simulated: the position is plotted
//             | { id, label, color, pos, trace, dt }],        stored: the mass follows pos, the plot shows trace
//   y: { domain, ticks, label },  seconds, reach                optional axis, duration and rail half-width
//   pick: { K, channels: [[key, name]], levels }               backup: the viewer picks channel and intensity with
// }                                                             the mouse and presses play (no runs needed)
// The last run is the one that plays; earlier ones stay faint.

import { presence, tw } from "../stage.js";
import { layer } from "./util.js";
import { simulate, rng } from "../sandbox.js";

const gsap = window.gsap, d3 = window.d3;
const X0 = [8, 0], PLAY = 4.5;
const F = { x0: 317, x1: 1650, y0: 430, y1: 880 }, RAIL = 300;
const POSITION = { domain: [-4, 10], ticks: [-4, 0, 4, 8], label: "Position <tspan font-style=\"italic\">p</tspan>" };

export function simActor(root, consts) {
  const el = layer(root, "sim plot", `
    <defs><clipPath id="sim-clip"><rect data-id="clip" x="${F.x0}" y="${F.y0 - 20}" width="0" height="${F.y1 - F.y0 + 40}"/></clipPath></defs>
    <g data-id="axes"></g>
    <line class="base" x1="${F.x0}" x2="${F.x1}" y1="${RAIL}" y2="${RAIL}"/>
    <text x="${F.x0 - 41}" y="${RAIL + 8}" text-anchor="end">rail</text>
    <g data-id="old"></g><g data-id="now" clip-path="url(#sim-clip)"></g>
    <g data-id="labels"></g>
    <circle data-id="mass" r="17"/>`);
  // Controls of the backup simulation: plain elements, not buttons, so that they never take the keyboard focus.
  const panel = document.createElement("div");
  panel.className = "sim-controls";
  el.appendChild(panel);
  const q = (id) => el.querySelector(`[data-id="${id}"]`);
  const c = { h: consts.h, T: consts.T };
  const r = rng(836);
  const noise = { m: Float64Array.from({ length: 2 * c.T }, r.normal), c: Float64Array.from({ length: c.T }, r.normal),
    p: Float64Array.from({ length: 6 * c.T }, r.normal) };
  let id = null, tween = null, pick = null;

  /** Draw the runs of a state; `play` animates the last one. */
  function render(state, play) {
    tween?.kill();
    const Y = state.y || POSITION, seconds = state.seconds ?? 10, reach = state.reach ?? 10;
    const y = d3.scaleLinear().domain(Y.domain).range([F.y1, F.y0]);
    const t = d3.scaleLinear().domain([0, seconds]).range([F.x0, F.x1]);
    // The rail is centred on the origin, where the controller brings the mass to rest.
    const rail = d3.scaleLinear().domain([-reach, reach]).range([F.x0, F.x1]);
    const railTicks = [-0.8, -0.4, 0.4, 0.8].map((f) => f * reach);
    q("axes").innerHTML = Y.ticks.map((v) => `<line class="${v ? "grid" : "base"}" x1="${F.x0 - 17}" x2="${F.x1 + 7}" y1="${y(v)}" y2="${y(v)}"/>
      <text x="${F.x0 - 41}" y="${y(v) + 8}" text-anchor="end">${String(v).replace("-", "−")}</text>`).join("") +
      `<text class="plot-title" x="${F.x0 - 100}" y="${F.y0 - 34}">${Y.label}</text>` +
      railTicks.map((v) => `<line class="grid" x1="${rail(v)}" x2="${rail(v)}" y1="${RAIL - 9}" y2="${RAIL + 9}"/>`).join("") +
      `<line class="base" x1="${rail(0)}" x2="${rail(0)}" y1="${RAIL - 20}" y2="${RAIL + 20}"/>
       <text class="xtick" x="${rail(0)}" y="${RAIL + 52}" text-anchor="middle">0</text>` +
      d3.range(0, seconds + 1e-9, 2).map((s) => `<text class="xtick" x="${t(s)}" y="${F.y1 + 40}" text-anchor="middle">${s} s</text>`).join("");

    const runs = state.runs.map((spec) => {
      let pos, trace, dt;
      if (spec.pos) ({ pos, trace, dt } = spec);
      else {
        const sigma = spec.channel ? consts.sigma[spec.channel][spec.level] : 0;
        pos = Array.from(simulate(c, spec.K, X0, noise, spec.channel, sigma).pos);
        trace = pos; dt = c.h;
      }
      const n = Math.min(pos.length, Math.round(seconds / dt) + 1);
      const lo = Y.domain[0] - 2, hi = Y.domain[1] + 2;
      const d = d3.line().x((_, k) => t(k * dt)).y((v) => y(Math.max(lo, Math.min(hi, v))))(trace.slice(0, n));
      return { ...spec, pos, n, d };
    });
    const last = runs[runs.length - 1];
    q("old").innerHTML = runs.slice(0, -1).map((s) => `<path class="line" stroke="${s.color}" opacity=".35" d="${s.d}"/>`).join("");
    q("now").innerHTML = `<path class="line" stroke="${last.color}" d="${last.d}"/>`;
    // Picked runs carry long names, so their legend sits above the plot, right-aligned.
    q("labels").innerHTML = state.pick
      ? `<text class="line-label" x="${F.x1}" y="${F.y0 - 34}" text-anchor="end">${runs.map((s, i) =>
        `<tspan style="fill:${s.color}" opacity="${i === runs.length - 1 ? 1 : 0.45}" dx="${i ? 40 : 0}">— ${s.label}</tspan>`).join("")}</text>`
      : runs.map((s, i) => `<text class="line-label" style="fill:${s.color}" x="${F.x1 + 30}" y="${F.y0 + 30 + i * 44}"
      opacity="${i === runs.length - 1 ? 1 : 0.45}">${s.label}</text>`).join("");
    const mass = q("mass"), clip = q("clip");
    mass.setAttribute("fill", last.color);
    const at = (p) => {
      const k = Math.min(last.n - 1, Math.round(p * (last.n - 1)));
      mass.setAttribute("cx", rail(Math.max(-reach, Math.min(reach, last.pos[k]))));
      mass.setAttribute("cy", RAIL);
      clip.setAttribute("width", (F.x1 - F.x0) * p + 4);
    };
    const prog = { p: 0 };
    at(play ? 0 : 1);
    if (play) tween = gsap.to(prog, { p: 1, duration: state.play ?? PLAY, delay: state.pick ? 0.1 : 0.8, ease: "none", onUpdate: () => at(prog.p) });
  }

  // Backup: the clean loop stays as the reference; play runs K on the picked channel and intensity.
  const choice = { channel: null, level: null };
  const clean = (K) => ({ id: "clean", label: "clean loop", color: "#0B2A3F", K });
  function controls(p) {
    const group = (name, key, items) => `<span class="k">${name}</span>${items.map(([v, t]) =>
      `<span class="opt${choice[key] === v ? " on" : ""}" role="button" data-${key}="${v}">${t}</span>`).join("")}`;
    panel.innerHTML = `${group("Channel", "channel", p.channels.map(([v]) => [v, v]))}<span class="gap"></span>` +
      `${group("Intensity", "level", p.levels.map((l) => [l, l]))}<span class="gap"></span>` +
      `<span class="opt play" role="button" data-play="1">▶ Play</span>`;
  }
  panel.addEventListener("click", (ev) => {
    const t = ev.target.closest(".opt");
    if (!t || !pick) return;
    if (t.dataset.channel) choice.channel = t.dataset.channel;
    if (t.dataset.level) choice.level = t.dataset.level;
    controls(pick);
    if (!t.dataset.play) return;
    const name = pick.channels.find(([v]) => v === choice.channel)[1];
    render({ pick, runs: [clean(pick.K), { id: "picked", label: `${name}, ${choice.level}`, color: "#F2A33A", K: pick.K,
      channel: choice.channel, level: choice.level }] }, true);
  });

  return {
    to(state, ctx) {
      presence(el, !!state, ctx);
      tw(panel, { autoAlpha: state?.pick ? 1 : 0 }, ctx, { duration: 0.4 });
      if (!state || state.id === id && ctx.animate) return;
      id = state.id;
      pick = state.pick || null;
      if (pick) {
        choice.channel ??= pick.channels[0][0];
        choice.level ??= pick.levels[pick.levels.length - 1];
        controls(pick);
        render({ ...state, runs: [clean(pick.K)] }, false);
        return;
      }
      // Stepping back shows the finished run instead of playing it again.
      render(state, ctx.animate && ctx.dir > 0);
    },
  };
}
