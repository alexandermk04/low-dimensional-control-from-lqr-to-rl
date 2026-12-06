// Why full-rank PG cannot remove K⊥ (thesis App. B.2.1, without the formulas): the observation space as a
// plane, the range of the lift U1 as a line through it. Clean observations lie on the line; a noisy one
// leaves it, and the part outside the range is what K⊥ turns into control.
// State: { step } with 1 = plane, range and the initial gain, 2 = clean observations, 3 = a noisy observation.

import { presence, tw } from "../stage.js";
import { layer, label, tex } from "./util.js";

const gsap = window.gsap;
const C = { x: 560, y: 720 }, A = (15 * Math.PI) / 180;
const d = { x: Math.cos(A), y: -Math.sin(A) }, up = { x: -Math.sin(A), y: -Math.cos(A) };
const at = (t, s = 0) => ({ x: C.x + t * d.x + s * up.x, y: C.y + t * d.y + s * up.y });
const CLEAN = [-330, -170, 60, 240];
const P = at(60), FOOT = at(130), NOISY = at(130, 280);

export function rangeActor(root) {
  const [e0, e1] = [at(-420), at(500)];
  const sq = 18, c1 = at(130 - sq), c2 = at(130 - sq, sq), c3 = at(130, sq);
  const el = layer(root, "range", `
    <defs>
      <marker id="range-noise" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0.8 L10,5 L0,9.2 z" fill="#0B2A3F"/></marker>
      <marker id="range-perp" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0.8 L10,5 L0,9.2 z" fill="#F2A33A"/></marker>
    </defs>
    <rect class="card-shape" x="120" y="270" width="990" height="670" rx="14"/>
    <line class="span" x1="${e0.x}" y1="${e0.y}" x2="${e1.x}" y2="${e1.y}"/>
    <g data-id="clean">${CLEAN.map((t) => { const p = at(t); return `<circle class="clean" cx="${p.x}" cy="${p.y}" r="14"/>`; }).join("")}</g>
    <g data-id="noise">
      <line class="along" x1="${P.x}" y1="${P.y}" x2="${FOOT.x}" y2="${FOOT.y}"/>
      <polyline class="corner" points="${c1.x},${c1.y} ${c2.x},${c2.y} ${c3.x},${c3.y}"/>
      <line class="perp" x1="${FOOT.x}" y1="${FOOT.y}" x2="${NOISY.x}" y2="${NOISY.y}" marker-end="url(#range-perp)"/>
      <line class="noise" x1="${P.x}" y1="${P.y}" x2="${NOISY.x}" y2="${NOISY.y}" marker-end="url(#range-noise)"/>
      <circle class="noisy" cx="${NOISY.x}" cy="${NOISY.y}" r="14"/>
    </g>`);
  const q = (id) => el.querySelector(`[data-id="${id}"]`);
  label(el, `observation space ${tex(String.raw`\mathbb R^{d_{\mathrm{in}}}`)}`, 150, 310, { ax: 0, cls: "small" });
  label(el, `range of ${tex("U_1")}`, e0.x + 10, e0.y + 50, { ax: 0, cls: "span-name" });
  const cleanName = label(el, "clean observations", at(-170).x + 30, at(-170).y + 56, { ax: -50, cls: "small" });
  const noiseName = label(el, `noisy ${tex("y_k")}`, NOISY.x - 26, NOISY.y - 8, { ax: -100, cls: "small" });
  const perpName = label(el, "outside the range", NOISY.x + 70, NOISY.y + 90, { ax: 0, cls: "perp-name" });

  // The initial gain, to the right of the plane.
  const gain = label(el, `<div class="gain">${tex(String.raw`\tilde K_0 = U_2^\top K_0 U_1^\top + K_\perp`)}</div>
    <div class="why">${tex(String.raw`U_2 \tilde K_0 U_1 = K_0`)}: the plant only sees ${tex("K_0")}</div>
    <div class="why">${tex(String.raw`K_\perp`)} only acts outside the range of ${tex("U_1")}</div>`, 1160, 600, { ax: 0, cls: "gain-block" });

  const clean = [q("clean"), cleanName], noisy = [q("noise"), noiseName, perpName];
  gsap.set([...clean, ...noisy], { autoAlpha: 0 });

  return {
    to(state, ctx) {
      presence(el, !!state, ctx);
      if (!state) return;
      tw(gain, { autoAlpha: 1 }, ctx);
      tw(clean, { autoAlpha: state.step >= 2 ? 1 : 0 }, ctx, { duration: 0.6 });
      tw(noisy, { autoAlpha: state.step >= 3 ? 1 : 0 }, ctx, { duration: 0.6 });
    },
  };
}
