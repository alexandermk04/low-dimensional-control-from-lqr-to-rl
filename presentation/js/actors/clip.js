// The clipped surrogate objective of PPO (thesis Eq. (4.1)), drawn as in Schulman et al. (2017, Fig. 1): the
// objective of one step over the probability ratio r, for a positive and for a negative advantage.
// State: { html, shown }   html: the formula above the panels; shown: 0 the formula only, 1 + panel Â > 0, 2 + panel Â < 0.

import { presence, tw } from "../stage.js";
import { layer, label } from "./util.js";

const gsap = window.gsap, d3 = window.d3;
const EPS = 0.2, W = 620, Y0 = 500, Y1 = 790;
const PANELS = [
  { x0: 230, sign: 1, title: R("\\hat A_k > 0"), cap: "Making a good action more likely pays off only up to 1 + ε" },
  { x0: 1070, sign: -1, title: R("\\hat A_k < 0"), cap: "Making a bad action less likely pays off only down to 1 − ε" },
];
function R(s) { return `\\(${s}\\)`; }

export function clipActor(root, math) {
  const el = layer(root, "clip");
  const svg = el.querySelector("svg");
  const formula = label(el, "", 960, 330, { cls: "clip-formula" });
  const panels = PANELS.map((p) => {
    const x = d3.scaleLinear().domain([0, 2]).range([p.x0, p.x0 + W]);
    const y = d3.scaleLinear().domain(p.sign > 0 ? [0, 2] : [-2, 0]).range([Y1, Y0]);
    // min{ r Â, clip(r, 1 − ε, 1 + ε) Â } with Â = ±1
    const f = (r) => Math.min(r * p.sign, Math.max(1 - EPS, Math.min(1 + EPS, r)) * p.sign);
    const pts = (rs) => rs.map((r) => `${x(r)},${y(f(r))}`).join(" ");
    // The flat part, where the gradient vanishes, in the accent colour.
    const flat = p.sign > 0 ? [1 + EPS, 2] : [0, 1 - EPS];
    const slope = p.sign > 0 ? [0, 1 + EPS] : [1 - EPS, 2];
    const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
    g.innerHTML = `
      ${[1 - EPS, 1, 1 + EPS].map((r) => `<line class="grid" x1="${x(r)}" x2="${x(r)}" y1="${Y0 - 10}" y2="${Y1 + 10}"/>`).join("")}
      <line class="base" x1="${x(0)}" x2="${x(2)}" y1="${y(0)}" y2="${y(0)}"/>
      <line class="base" x1="${x(0)}" x2="${x(0)}" y1="${Y0 - 20}" y2="${Y1}"/>
      <line class="raw" x1="${x(0)}" y1="${y(0)}" x2="${x(2)}" y2="${y(2 * p.sign)}"/>
      <polyline class="obj" points="${pts(slope)}"/>
      <polyline class="obj flat" points="${pts(flat)}"/>
      <circle class="old" cx="${x(1)}" cy="${y(p.sign)}" r="11"/>
      ${[[1 - EPS, "1 − ε"], [1, "1"], [1 + EPS, "1 + ε"]].map(([r, t]) => `<text class="tick" x="${x(r)}" y="${Y1 + 46}" text-anchor="middle">${t}</text>`).join("")}
      <text class="tick" x="${x(2)}" y="${Y1 + 46}" text-anchor="end" font-style="italic">r</text>`;
    svg.appendChild(g);
    const items = [g,
      label(el, p.title, x(1), Y0 - 70, { cls: "clip-title" }),
      label(el, R("L^{\\mathrm{CLIP}}"), x(0) - 16, Y0 - 34, { cls: "small", ax: -100 }),
      label(el, "old policy", x(1) + 22, y(p.sign) + (p.sign > 0 ? 34 : -34), { cls: "small", ax: 0 }),
      label(el, p.cap, x(1), Y1 + 118, { cls: "clip-cap" }),
    ];
    return items;
  });
  math(el);
  gsap.set(panels.flat(), { autoAlpha: 0 });
  let html = null;

  return {
    to(state, ctx) {
      presence(el, !!state, ctx);
      if (!state) return;
      if (state.html !== html) { html = state.html; formula.innerHTML = html; math(formula); }
      panels.forEach((items, i) => tw(items, { autoAlpha: (state.shown ?? 2) > i ? 1 : 0 }, ctx, { duration: 0.5 }));
    },
  };
}
