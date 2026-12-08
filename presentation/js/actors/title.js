// Title and closing scene: logo, thesis title and one line of context.
// State: {} for the title, { closing: true } for the closing scene.

import { presence, tw } from "../stage.js";

export function titleActor(root) {
  const el = document.createElement("div");
  el.className = "layer title-block";
  el.innerHTML = `
    <img class="logo" src="assets/tuhh-logo-en.svg" alt="TUHH Hamburg University of Technology">
    <div class="opening">
      <h1>Low-Dimensional Control under Embodiment Constraints: From LQR to Reinforcement Learning</h1>
      <p>Alexander Michael Kranz · Bachelor's thesis defense · December 8, 2026<br>
         Examiners: Prof. Dr. Nihat Ay, Dr. Adwait Datar</p>
      <p class="credit">Design and animations created with Claude Code<br>Design Idea from SlideSpeak</p>
    </div>
    <div class="closing">
      <h1>Thank You</h1>
      <blockquote>How does enforcing low-dimensional structures in controllers for embodied agents affect their
        performance and robustness to noise?</blockquote>
      <p>Code and results: github.com/alexandermk04/low-dimensional-control-from-lqr-to-rl</p>
    </div>`;
  root.appendChild(el);
  const [opening, closing] = [el.querySelector(".opening"), el.querySelector(".closing")];
  return {
    to(state, ctx) {
      const entered = presence(el, !!state, ctx) && !!state;
      if (!state) return;
      // When the layer itself arrives, the right half is already in place; cross-fading here would
      // flash the title on the way to the closing scene.
      const at = entered ? { ...ctx, animate: false } : ctx;
      tw(opening, { autoAlpha: state.closing ? 0 : 1 }, at);
      tw(closing, { autoAlpha: state.closing ? 1 : 0 }, at);
    },
  };
}
