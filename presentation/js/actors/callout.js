// One statement alone in the middle of the stage, e.g. the hypothesis of Part I. It rises from
// the bottom edge and sinks back to it when the talk moves on, in either direction.
// State: { kicker, html, cls }

import { tw } from "../stage.js";

const gsap = window.gsap;
const RISE = 340;

export function calloutActor(root, math) {
  const el = document.createElement("div");
  el.className = "layer callout";
  el.innerHTML = `<div class="box"><div class="kicker"></div><div class="text"></div></div>`;
  root.appendChild(el);
  const [kicker, text] = el.firstChild.children;
  let key = null;

  return {
    to(state, ctx) {
      const next = state ? `${state.kicker}|${state.html}` : null;
      if (next === key) return;
      key = next;
      if (!state) { tw(el, { autoAlpha: 0, y: RISE }, ctx, { duration: 0.55, ease: "power2.in" }); return; }
      el.className = `layer callout${state.cls ? ` ${state.cls}` : ""}`;
      kicker.textContent = state.kicker || "";
      text.innerHTML = state.html;
      math(text);
      if (ctx.animate) gsap.set(el, { autoAlpha: 0, y: RISE });
      tw(el, { autoAlpha: 1, y: 0 }, ctx, { duration: 0.9, delay: 0.3, ease: "power3.out" });
    },
  };
}
