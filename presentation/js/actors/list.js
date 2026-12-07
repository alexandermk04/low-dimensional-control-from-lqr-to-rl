// Rows of text or equations that appear one per click: equations, findings, and short lists.
// State: { id, kind: "equations" | "findings" | "columns" | "defs", items: [{ html, name, head, col, alt, swapped, reason }], shown }
// A new id replaces the content; within one id, `shown` and `swapped` change by click. A swapped
// row shows its `alt` text in place of the original one. "defs" puts a name next to each formula.

import { presence, tw } from "../stage.js";

const gsap = window.gsap;

export function listActor(root, math) {
  const el = document.createElement("div");
  el.className = "layer list";
  root.appendChild(el);
  let id = null, rows = [];

  function build(state) {
    const row = (it, i) => `
      <div class="row${it.head ? " head" : ""}">
        ${state.kind === "findings" && !it.head ? `<span class="no">${it.no ?? i + 1}</span>` : ""}
        ${it.name ? `<span class="name">${it.name}</span>` : ""}
        <div class="body"><span class="line">${it.html}</span>${it.alt ? `<span class="alt">${it.alt}</span>` : ""}${it.reason ? `<span class="reason">${it.reason}</span>` : ""}</div>
      </div>`;
    // Columns: items are given column by column, so the DOM order is the click order.
    const body = state.kind === "columns"
      ? [1, 2].map((c) => `<div class="col">${state.items.map((it, i) => (it.col === c ? row(it, i) : "")).join("")}</div>`).join("")
      : state.items.map(row).join("");
    el.innerHTML = `<div class="rows ${state.kind}${state.dense ? " dense" : ""}${state.compact ? " compact" : ""}">${body}</div>`;
    math(el);
    rows = [...el.querySelectorAll(".row")];
    gsap.set(rows, { autoAlpha: 0 });
  }

  return {
    to(state, ctx) {
      presence(el, !!state, ctx);
      if (!state) return;
      if (state.id !== id) { id = state.id; build(state); }
      const shown = state.shown ?? state.items.length;
      rows.forEach((row, i) => {
        const it = state.items[i], on = i < shown;
        tw(row, { autoAlpha: on ? 1 : 0, y: on ? 0 : 16 }, ctx, { duration: 0.5 });
        row.classList.toggle("swapped", !!it.swapped && on);
        row.classList.toggle("snap", !ctx.animate);
      });
    },
  };
}
