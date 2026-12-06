// The three parts of the talk as stops on a vertical dotted line, one per click: part, name and the
// controller of that part. Stops not reached yet show only their empty dot.
// State: { items: [{ kicker, title, html }], shown }

import { presence, tw } from "../stage.js";

const gsap = window.gsap;

export function agendaActor(root, math) {
  const el = document.createElement("div");
  el.className = "layer agenda";
  root.appendChild(el);
  let stops = [], built = false;

  return {
    to(state, ctx) {
      presence(el, !!state, ctx);
      if (!state) return;
      if (!built) {
        built = true;
        el.innerHTML = `<div class="timeline"><div class="rope"></div>${state.items.map((it) => `<div class="stop">
          <span class="dot"></span><div class="name"><span class="kicker">${it.kicker}</span><b>${it.title}</b></div>
          <div class="eq">${it.html}</div></div>`).join("")}</div>`;
        math(el);
        stops = [...el.querySelectorAll(".stop")].map((s) => ({ dot: s.querySelector(".dot"), parts: [...s.querySelectorAll(":scope > .name, :scope > .eq")] }));
        stops.forEach((s) => gsap.set(s.parts, { autoAlpha: 0 }));
      }
      stops.forEach((s, i) => {
        const on = i < state.shown;
        s.dot.classList.toggle("on", on);
        tw(s.parts, { autoAlpha: on ? 1 : 0, x: on ? 0 : -16 }, ctx, { duration: 0.6 });
      });
    },
  };
}
