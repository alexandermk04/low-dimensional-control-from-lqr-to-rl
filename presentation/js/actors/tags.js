// Solver names as shared elements: the same six tags label the architecture rows and the bars,
// and glide between the two places.
// State: { [solver key]: { x, y, ax, alpha } }, ax = 0 left-aligned, -50 centred.

import { tw } from "../stage.js";

const gsap = window.gsap;

export function tagsActor(root, solvers) {
  const el = document.createElement("div");
  el.className = "layer tags";
  root.appendChild(el);
  gsap.set(el, { autoAlpha: 1 });
  const tags = Object.fromEntries(solvers.map(({ key, abbr }) => {
    const t = document.createElement("div");
    t.className = "tag";
    t.textContent = abbr;
    el.appendChild(t);
    gsap.set(t, { autoAlpha: 0, yPercent: -50 });
    return [key, t];
  }));

  return {
    to(state, ctx) {
      for (const [key, t] of Object.entries(tags)) {
        const s = state?.[key];
        if (!s || !s.alpha) { tw(t, { autoAlpha: 0 }, ctx, { duration: 0.5 }); continue; }
        // A tag that was hidden appears in place instead of flying in from its last position.
        if (Number(gsap.getProperty(t, "opacity")) === 0) gsap.set(t, { x: s.x, y: s.y, xPercent: s.ax });
        tw(t, { x: s.x, y: s.y, xPercent: s.ax, autoAlpha: s.alpha }, ctx);
      }
    },
  };
}
