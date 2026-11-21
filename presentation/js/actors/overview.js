// Overview of the backup topics after the closing scene: one panel per topic, opened with the mouse.
// The stage (stage.js) opens the beat named in data-goto and leads back here at the end of the topic.
// State: { topics: [{ title, text, ref, first, count }] }. The panels are plain elements, not buttons,
// so that they never hold the keyboard focus that the clicker keys need.

import { presence } from "../stage.js";

export function overviewActor(root, math) {
  const el = document.createElement("div");
  el.className = "layer overview";
  root.appendChild(el);
  let built = false;

  return {
    to(state, ctx) {
      presence(el, !!state, ctx);
      if (!state || built) return;
      built = true;
      el.innerHTML = `<div class="panels">${state.topics.map((t) => `
        <div class="panel" role="button" data-goto="${t.first}">
          <span class="ref">${t.ref}</span>
          <b>${t.title}</b>
          <span class="text">${t.text}</span>
          <span class="count">${t.count} ${t.count === 1 ? "slide" : "slides"}</span>
        </div>`).join("")}</div>`;
      math(el);
    },
  };
}
