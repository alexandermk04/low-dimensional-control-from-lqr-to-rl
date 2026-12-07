// A schematic of boxes and arrows, built click by click (backup: where PPO is used, actor and critic, N4SID).
// State: {
//   id,
//   nodes: [{ id, x, y, w, h, html, title, cap, at, until, cls }],   x, y: centre of the box; `title` sits above it, `cap` below
//   edges: [{ d, at, until, cls, arrow, labels: [{ html, x, y, ax }] }],   d: SVG path in stage coordinates; arrow: false for a plain line
//   shown,                                     elements with at <= shown <= until are visible (`at` defaults to 1, `until` to the end)
// }  A new id rebuilds the schematic; within one id, `shown` changes by click.

import { presence, tw } from "../stage.js";
import { layer, label, ARROW } from "./util.js";

const gsap = window.gsap;
const NS = "http://www.w3.org/2000/svg";

export function flowActor(root, math) {
  // Own marker id: a marker inside another, hidden layer would hide the arrowheads.
  const el = layer(root, "flow", `<defs>${ARROW.replace('id="arrow"', 'id="flow-arrow"')}</defs><g data-id="edges"></g>`);
  const wires = el.querySelector('[data-id="edges"]');
  let id = null, parts = [];

  const div = (cls, html, css) => {
    const d = document.createElement("div");
    d.className = cls;
    d.innerHTML = html;
    d.style.cssText = css;
    el.appendChild(d);
    return d;
  };

  function build(state) {
    wires.innerHTML = "";
    el.querySelectorAll(":scope > div").forEach((n) => n.remove());
    parts = [];
    for (const n of state.nodes) {
      const items = [div(`flow-node ${n.cls || ""}`, n.html,
        `left:${n.x - n.w / 2}px;top:${n.y - n.h / 2}px;width:${n.w}px;height:${n.h}px`)];
      if (n.title) items.push(label(el, n.title, n.x, n.y - n.h / 2 - 32, { cls: "flow-title" }));
      if (n.cap) items.push(div("flow-cap", n.cap, `left:${n.x - n.w / 2 - 10}px;top:${n.y + n.h / 2 + 16}px;width:${n.w + 20}px`));
      parts.push({ items, at: n.at ?? 1, until: n.until ?? Infinity });
    }
    for (const e of state.edges || []) {
      const p = document.createElementNS(NS, "path");
      p.setAttribute("class", `wire ${e.cls || ""}`);
      p.setAttribute("d", e.d);
      if (e.arrow !== false) p.setAttribute("marker-end", "url(#flow-arrow)");
      wires.appendChild(p);
      const labs = (e.labels || []).map((l) => label(el, l.html, l.x, l.y, { cls: `flow-edge ${l.cls || ""}`, ax: l.ax ?? -50 }));
      parts.push({ items: [p, ...labs], at: e.at ?? 1, until: e.until ?? Infinity });
    }
    math(el);
    parts.forEach((pt) => gsap.set(pt.items, { autoAlpha: 0 }));
  }

  return {
    to(state, ctx) {
      presence(el, !!state, ctx);
      if (!state) return;
      if (state.id !== id) { id = state.id; build(state); }
      const shown = state.shown ?? Infinity;
      parts.forEach((pt) => tw(pt.items, { autoAlpha: pt.at <= shown && shown <= pt.until ? 1 : 0 }, ctx, { duration: 0.5 }));
    },
  };
}
