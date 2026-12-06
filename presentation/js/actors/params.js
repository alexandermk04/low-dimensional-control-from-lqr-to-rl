// Actor parameters under large inflation (thesis Tab. 4.2) as bars.
// State: { step } with 0 = totals, 1 = frozen share hatched and trained counts,
// 2 = only StE, OrB and FcE remain and move next to each other.

import { presence, tw } from "../stage.js";
import { layer, label } from "./util.js";

const gsap = window.gsap;

export const ORDER = ["ppo_encoder", "ppo_linear", "ppo_mlp", "ppo_encoder_scalable", "ppo_bottleneck", "ppo_fc_extractor"];
const FOCUS = ["ppo_encoder", "ppo_bottleneck", "ppo_fc_extractor"];
const X0 = 440, PITCH = 246, BW = 150, Y0 = 880, MAX = 350000, HEIGHT = 560;
export const TAG_Y = 922;
/** Whether a solver's bar is shown at a step, and where its centre is. */
export const shownAt = (key, step) => step < 2 || FOCUS.includes(key);
export const barX = (key, step = 0) =>
  X0 + PITCH * (step < 2 ? ORDER.indexOf(key) : 1.5 + FOCUS.indexOf(key));
const y = (v) => Y0 - (v / MAX) * HEIGHT;
const int = (v) => Math.round(v).toLocaleString("en-US");

/** A bar from `bottom` up to `top` with a rounded top; `inset` keeps a stroke inside the bar's edge. */
function shape(xc, top, bottom = Y0, inset = 0) {
  const l = xc - BW / 2 + inset, r = xc + BW / 2 - inset;
  top += inset;
  const c = Math.max(0, Math.min(12 - inset, (bottom - top) / 2));
  return `M${l},${bottom} L${l},${top + c} Q${l},${top} ${l + c},${top} L${r - c},${top} Q${r},${top} ${r},${top + c} L${r},${bottom} Z`;
}

export function paramsActor(root, data) {
  const color = Object.fromEntries(data.solvers.map((s) => [s.key, s.color]));
  const items = ORDER.map((key) => {
    const { total, frozen } = data.params[`${key}|large`];
    return { key, total, frozen, trained: total - frozen, color: color[key] };
  });
  const ticks = [0, 100000, 200000, 300000];
  const STROKE = 3;

  const el = layer(root, "params", `
    <defs>${items.map((it) => `<pattern id="hatch-${it.key}" width="13" height="13" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="13" height="13" fill="#fff"/><rect width="5" height="13" fill="${it.color}"/></pattern>`).join("")}</defs>
    ${ticks.map((t) => `<line class="${t ? "grid" : "base"}" x1="300" x2="1800" y1="${y(t)}" y2="${y(t)}"/>
      <text x="276" y="${y(t) + 8}" text-anchor="end">${t ? t / 1000 + "k" : "0"}</text>`).join("")}
    <text class="plot-title" data-id="ylabel" x="200" y="${y(MAX) - 34}">Actor parameters</text>
    ${items.map((it) => `<path data-bar="${it.key}" fill="${it.color}"/>
      <path data-frozen="${it.key}" fill="url(#hatch-${it.key})" stroke="${it.color}" stroke-width="${STROKE}"/>`).join("")}`);

  items.forEach((it) => {
    it.bar = el.querySelector(`[data-bar="${it.key}"]`);
    it.hatch = el.querySelector(`[data-frozen="${it.key}"]`);
    it.hasHatch = y(it.trained) - y(it.total) > 6;
    it.value = label(el, int(it.total), barX(it.key), y(it.total) - 24, { cls: "val" });
    it.shown = { v: it.total };
    // The hatched share sits on top of the trained part; its stroke stays inside the bar's outline.
    it.hatchShape = (x) => shape(x, y(it.total), y(it.trained), STROKE / 2);
    if (it.hasHatch) {
      it.frozenLabel = label(el, `${int(it.frozen)} frozen`, barX(it.key), (y(it.total) + y(it.trained)) / 2, { cls: "val pill" });
    }
    gsap.set(it.bar, { attr: { d: shape(barX(it.key), y(it.total)) } });
    gsap.set(it.hatch, { attr: { d: it.hatchShape(barX(it.key)) }, autoAlpha: 0 });
    if (it.frozenLabel) gsap.set(it.frozenLabel, { autoAlpha: 0 });
  });

  return {
    to(state, ctx) {
      const entered = presence(el, !!state, ctx) && !!state;
      if (!state) return;
      const { step } = state;
      el.querySelector("[data-id=ylabel]").textContent = step >= 1 ? "Actor parameters trained by PPO" : "Actor parameters";
      items.forEach((it, i) => {
        const x = barX(it.key, step), alpha = shownAt(it.key, step) ? 1 : 0;
        const grow = entered && ctx.animate;
        if (grow) {
          gsap.set(it.bar, { attr: { d: shape(x, Y0) } });
          gsap.set(it.value, { autoAlpha: 0 });
        }
        tw(it.bar, { attr: { d: shape(x, y(it.total)) }, autoAlpha: alpha }, ctx, { delay: grow ? 0.25 + i * 0.06 : 0 });
        tw(it.value, { autoAlpha: alpha }, ctx, { delay: grow ? 0.7 + i * 0.06 : 0, duration: 0.5 });
        // From step 1 the number counts down to the parameters that PPO trains.
        tw(it.shown, { v: step >= 1 ? it.trained : it.total, onUpdate: () => { it.value.textContent = int(it.shown.v); } }, ctx);
        const onHatch = step >= 1 && it.hasHatch;
        tw(it.value, { x, y: (onHatch ? y(it.trained) : y(it.total)) - 24 }, ctx);
        it.value.classList.toggle("pill", onHatch);
        tw(it.hatch, { attr: { d: it.hatchShape(x) }, autoAlpha: onHatch ? alpha : 0 }, ctx);
        if (it.frozenLabel) tw(it.frozenLabel, { x, autoAlpha: onHatch ? alpha : 0 }, ctx);
      });
    },
  };
}
