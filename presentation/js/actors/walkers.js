// Motivation: walking machines side by side, one per click (McGeer's passive walker, then a humanoid that falls),
// each with its name and year, and the credits of the shown media as a footnote.
// A clip starts from the beginning when its card appears (and on R) and loops while the card is shown. A missing file shows its expected path instead.
// State: { items: [{ id, kind: "video" | "image", src, name, year, credit }], shown }

import { presence, tw } from "../stage.js";

const gsap = window.gsap;

export function walkersActor(root) {
  const el = document.createElement("div");
  el.className = "layer walkers";
  root.appendChild(el);
  let key = null, cards = [], credits = null, shown = 0;

  const media = (it) => {
    const m = document.createElement(it.kind === "video" ? "video" : "img");
    if (it.kind === "video") Object.assign(m, { muted: true, playsInline: true, loop: true, preload: "auto" });
    m.addEventListener("error", () => m.parentElement?.classList.add("missing"));
    m.src = it.src;
    return m;
  };

  return {
    to(state, ctx) {
      const entered = presence(el, !!state, ctx) && !!state;
      if (!state) { el.querySelectorAll("video").forEach((v) => v.pause()); return; }
      const next = JSON.stringify(state.items);
      if (next !== key) {
        key = next;
        shown = 0;
        el.innerHTML = state.items.map((it, i) => `<figure class="card" style="left:${i ? 1000 : 160}px">
          <div class="frame" data-src="${it.src}"></div>
          <figcaption><span class="name">${it.name}</span><span class="year">${it.year}</span></figcaption></figure>`).join("") +
          `<p class="credits"></p>`;
        cards = [...el.querySelectorAll(".card")];
        cards.forEach((c, i) => { c.querySelector(".frame").appendChild(media(state.items[i])); gsap.set(c, { autoAlpha: 0 }); });
        credits = el.querySelector(".credits");
      }
      const before = entered ? 0 : shown;
      shown = state.shown ?? state.items.length;
      cards.forEach((c, i) => {
        const on = i < shown;
        if (on && i >= before && ctx.animate) gsap.set(c, { y: 60 });
        tw(c, { autoAlpha: on ? 1 : 0, y: 0 }, ctx, { duration: 0.6, delay: on && i >= before ? 0.15 : 0 });
        const v = c.querySelector("video");
        if (!v) return;
        // Play from the start whenever the card appears (also on R, which re-enters the beat).
        if (on && i >= before) { v.currentTime = 0; v.play().catch(() => {}); }
        if (!on) v.pause();
      });
      credits.innerHTML = state.items.slice(0, shown).map((it) => it.credit).join(" · ");
    },
  };
}
