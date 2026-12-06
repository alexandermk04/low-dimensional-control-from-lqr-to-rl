// Low-dimensional dynamics between high-dimensional observation and actuation (thesis Ch. 1, Sec. 2.2):
// one bow-tie, drawn with the same trapezoids as the lift and projection of the loop, whose labels
// switch from one example to the next. On a switch the labels hand over column by column (the old one
// lifts out, the new one rises in) while the trapezoids take the proportions of the new example.
// State: { example } = index into EXAMPLES.

import { presence, tw } from "../stage.js";
import { layer, label } from "./util.js";

const gsap = window.gsap;
const EXAMPLES = [
  { name: "Nature", obs: "many sensors", state: "internal state", note: "synergies", act: "many muscles", wide: [110, 110] },
  { name: "Self-driving car", obs: "high-dimensional image", state: "dynamics", note: "", act: "many actuators", wide: [140, 100] },
];
const Y = 600, L = [440, 800], N = { x: 960, w: 250, h: 64 }, R = [1120, 1480], NARROW = 22, SHIFT = 34;

export function bowtieActor(root) {
  const trapL = (w) => `M${L[0]},${Y - w} L${L[1]},${Y - NARROW} L${L[1]},${Y + NARROW} L${L[0]},${Y + w} Z`;
  const trapR = (w) => `M${R[0]},${Y - NARROW} L${R[1]},${Y - w} L${R[1]},${Y + w} L${R[0]},${Y + NARROW} Z`;
  const el = layer(root, "bowtie", `
    <path class="trap" data-id="left" d="${trapL(EXAMPLES[0].wide[0])}"/>
    <path class="wire" d="M${L[1]},${Y} L${N.x - N.w / 2},${Y}"/>
    <rect class="card-shape node" x="${N.x - N.w / 2}" y="${Y - N.h / 2}" width="${N.w}" height="${N.h}" rx="14"/>
    <path class="wire" d="M${N.x + N.w / 2},${Y} L${R[0]},${Y}"/>
    <path class="trap" data-id="right" d="${trapR(EXAMPLES[0].wide[1])}"/>`);
  const left = el.querySelector("[data-id=left]"), right = el.querySelector("[data-id=right]");
  const W = Math.max(...EXAMPLES.flatMap((e) => e.wide));
  label(el, "observation", (L[0] + L[1]) / 2, Y - W - 44, { cls: "small" });
  label(el, "actuation", (R[0] + R[1]) / 2, Y - W - 44, { cls: "small" });

  // One slot per label position, in reading order; each example has its own label in every slot.
  const SLOTS = [
    { key: "name", x: 96, y: Y, ax: 0, cls: "row-name" },
    { key: "obs", x: (L[0] + L[1]) / 2, y: Y + W + 40 },
    { key: "state", x: N.x, y: Y, cls: "in-node" },
    { key: "note", x: N.x, y: Y + N.h / 2 + 34, cls: "small" },
    { key: "act", x: (R[0] + R[1]) / 2, y: Y + W + 40 },
  ];
  const labels = EXAMPLES.map((e) => SLOTS.map((s) => label(el, e[s.key], s.x, s.y, { ax: s.ax ?? -50, cls: s.cls || "" })));
  gsap.set(labels.flat(), { autoAlpha: 0 });
  let shown = null;

  return {
    to(state, ctx) {
      presence(el, !!state, ctx);
      if (!state) return;
      const next = state.example;
      const e = EXAMPLES[next];
      tw(left, { attr: { d: trapL(e.wide[0]) } }, ctx, { duration: 0.9 });
      tw(right, { attr: { d: trapR(e.wide[1]) } }, ctx, { duration: 0.9 });
      if (shown === next) return;
      // The first time (or after a jump) the labels simply appear; between examples they hand over.
      const hand = ctx.animate && shown !== null;
      labels.forEach((set, i) => set.forEach((lab, k) => {
        const s = SLOTS[k], on = i === next, delay = hand ? k * 0.09 : 0;
        if (on) {
          if (hand) gsap.set(lab, { y: s.y + SHIFT * ctx.dir });
          // Each new label rises only once the old one in its slot has gone, so the two never overlap.
          tw(lab, { autoAlpha: 1, y: s.y }, ctx, { duration: 0.5, delay: delay + (hand ? 0.32 : 0), ease: "power3.out" });
        } else if (Number(gsap.getProperty(lab, "opacity")) > 0) {
          tw(lab, { autoAlpha: 0, y: s.y - SHIFT * ctx.dir }, ctx, { duration: 0.3, delay, ease: "power2.in" });
        } else {
          gsap.set(lab, { y: s.y });
        }
      }));
      shown = next;
    },
  };
}
