// A block of text or an equation placed next to another actor, e.g. a formula to the right of a chart.
// State: { id, html, x, y, w }  (x, y: left edge and vertical centre in stage coordinates)

import { presence } from "../stage.js";

export function asideActor(root, math) {
  const el = document.createElement("div");
  el.className = "layer aside";
  el.innerHTML = `<div class="block"></div>`;
  root.appendChild(el);
  const block = el.firstChild;
  let id = null;

  return {
    to(state, ctx) {
      presence(el, !!state, ctx);
      if (!state || state.id === id) return;
      id = state.id;
      block.innerHTML = state.html;
      math(block);
      Object.assign(block.style, { left: `${state.x}px`, top: `${state.y}px`, width: `${state.w}px` });
    },
  };
}
