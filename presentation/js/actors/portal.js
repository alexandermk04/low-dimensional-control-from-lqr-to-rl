// The controller block as a portal: entering a part "inside the controller", the block of the
// loop grows into the panel that holds the next scenes, and shrinks back on the way out.
// State: {} (panel shown) or null.

import { tw } from "../stage.js";
import { CONTROLLER } from "./loop.js";

const gsap = window.gsap;
const PANEL = { x: 56, y: 250, w: 1808, h: 700 };
const box = (b) => ({ x: b.x - 2, y: b.y - 2, width: b.w + 4, height: b.h + 4 });

export function portalActor(root) {
  const el = document.createElement("div");
  el.className = "portal";
  root.appendChild(el);
  gsap.set(el, { autoAlpha: 0, ...box(PANEL) });
  let on = false;

  return {
    to(state, ctx) {
      if (!!state === on) return;
      on = !!state;
      gsap.killTweensOf(el);   // also the delayed hand-over below, should the talk turn around quickly
      const zoom = ctx.transition === "zoom" && ctx.animate;
      if (on) {
        if (zoom) gsap.set(el, { autoAlpha: 1, ...box(CONTROLLER) });
        tw(el, { autoAlpha: 1, ...box(PANEL) }, ctx, { duration: 0.9 });
      } else if (zoom) {
        // Back onto the controller block, then hand over to the loop's own block.
        tw(el, box(CONTROLLER), ctx, { duration: 0.9 });
        gsap.to(el, { autoAlpha: 0, duration: 0.15, delay: 0.9 });
      } else {
        tw(el, { autoAlpha: 0 }, ctx, { duration: 0.5 });
      }
    },
  };
}
