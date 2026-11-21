// Scripted simulation of the double integrator (specs.md §6): planned, repeatable runs from the
// same initial state and with fixed noise draws, drawn as the mass on its rail and its position
// over time. Illustrative (one episode, base inflation), not a stored run.
// State: { id, runs: [{ id, label, color, K, channel, level }] }  The last run is the one that plays.

import { presence } from "../stage.js";
import { layer } from "./util.js";
import { simulate, rng } from "../sandbox.js";

const gsap = window.gsap, d3 = window.d3;
const X0 = [8, 0], SECONDS = 10, PLAY = 4.5;
const F = { x0: 317, x1: 1650, y0: 430, y1: 880 }, RAIL = 330;

export function simActor(root, consts) {
  const el = layer(root, "sim plot", `
    <defs><clipPath id="sim-clip"><rect data-id="clip" x="${F.x0}" y="${F.y0 - 20}" width="0" height="${F.y1 - F.y0 + 40}"/></clipPath></defs>
    <g data-id="axes"></g>
    <line class="base" x1="${F.x0}" x2="${F.x1}" y1="${RAIL}" y2="${RAIL}"/>
    <text x="${F.x0 - 41}" y="${RAIL + 8}" text-anchor="end">rail</text>
    <g data-id="old"></g><g data-id="now" clip-path="url(#sim-clip)"></g>
    <g data-id="labels"></g>
    <circle data-id="mass" r="17"/>`);
  const q = (id) => el.querySelector(`[data-id="${id}"]`);
  const n = Math.round(SECONDS / consts.h);
  const c = { h: consts.h, T: consts.T };
  const r = rng(836);
  const noise = { m: Float64Array.from({ length: 2 * c.T }, r.normal), c: Float64Array.from({ length: c.T }, r.normal),
    p: Float64Array.from({ length: 6 * c.T }, r.normal) };
  const y = d3.scaleLinear().domain([-4, 10]).range([F.y1, F.y0]);
  const t = d3.scaleLinear().domain([0, SECONDS]).range([F.x0, F.x1]);
  // The rail is centred on the origin, where the controller brings the mass to rest.
  const REACH = 10, rail = d3.scaleLinear().domain([-REACH, REACH]).range([F.x0, F.x1]);
  q("axes").innerHTML = [-4, 0, 4, 8].map((v) => `<line class="${v ? "grid" : "base"}" x1="${F.x0 - 17}" x2="${F.x1 + 7}" y1="${y(v)}" y2="${y(v)}"/>
    <text x="${F.x0 - 41}" y="${y(v) + 8}" text-anchor="end">${v}</text>`).join("") +
    [-8, -4, 4, 8].map((v) => `<line class="grid" x1="${rail(v)}" x2="${rail(v)}" y1="${RAIL - 9}" y2="${RAIL + 9}"/>`).join("") +
    `<line class="base" x1="${rail(0)}" x2="${rail(0)}" y1="${RAIL - 20}" y2="${RAIL + 20}"/>
     <text class="xtick" x="${rail(0)}" y="${RAIL + 52}" text-anchor="middle">0</text>` +
    [0, 2, 4, 6, 8, 10].map((s) => `<text class="xtick" x="${t(s)}" y="${F.y1 + 40}" text-anchor="middle">${s} s</text>`).join("");
  let id = null, tween = null;

  function run(spec) {
    const sigma = spec.channel ? consts.sigma[spec.channel][spec.level] : 0;
    const out = simulate(c, spec.K, X0, noise, spec.channel, sigma);
    const pos = Array.from(out.pos.slice(0, n));
    const d = d3.line().x((_, k) => t(k * c.h)).y((v) => y(Math.max(-6, Math.min(12, v))))(pos);
    return { pos, d };
  }

  return {
    to(state, ctx) {
      presence(el, !!state, ctx);
      if (!state || state.id === id && ctx.animate) return;
      id = state.id;
      tween?.kill();
      const runs = state.runs.map((s) => ({ ...s, ...run(s) }));
      const last = runs[runs.length - 1];
      q("old").innerHTML = runs.slice(0, -1).map((s) => `<path class="line" stroke="${s.color}" opacity=".35" d="${s.d}"/>`).join("");
      q("now").innerHTML = `<path class="line" stroke="${last.color}" d="${last.d}"/>`;
      q("labels").innerHTML = runs.map((s, i) => `<text class="line-label" style="fill:${s.color}" x="${F.x1 + 30}" y="${F.y0 + 30 + i * 44}"
        opacity="${i === runs.length - 1 ? 1 : 0.45}">${s.label}</text>`).join("");
      const mass = q("mass"), clip = q("clip");
      mass.setAttribute("fill", last.color);
      const at = (p) => {
        const k = Math.min(n - 1, Math.round(p * (n - 1)));
        mass.setAttribute("cx", rail(Math.max(-REACH, Math.min(REACH, last.pos[k]))));
        mass.setAttribute("cy", RAIL);
        clip.setAttribute("width", (F.x1 - F.x0) * p + 4);
      };
      const prog = { p: 0 };
      // Stepping back shows the finished run instead of playing it again.
      const play = ctx.animate && ctx.dir > 0;
      at(play ? 0 : 1);
      if (play) tween = gsap.to(prog, { p: 1, duration: PLAY, delay: 0.8, ease: "none", onUpdate: () => at(prog.p) });
    },
  };
}
