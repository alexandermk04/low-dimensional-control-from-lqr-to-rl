// The double integrator as a picture: a mass on a rail that swings left and right and comes to
// rest at the origin. Illustrative (an underdamped gain, so that the motion is visible).
// State: { eq: bool }  eq = the state-space model is shown below the rail.

import { presence, tw } from "../stage.js";
import { layer, label, tex } from "./util.js";
import { simulate } from "../sandbox.js";

const gsap = window.gsap;
const X0 = 410, X1 = 1510, Y = 500, REACH = 10, SECONDS = 9, PLAY = 6.5;
const MODEL = String.raw`x = \begin{bmatrix} p \\ \dot p \end{bmatrix},\quad x_{k+1} = A x_k + B u_k,\quad A = \begin{bmatrix} 1 & h \\ 0 & 1 \end{bmatrix},\quad B = \begin{bmatrix} h^2/2 \\ h \end{bmatrix}`;

export function massActor(root, consts) {
  const x = (p) => (X0 + X1) / 2 + (p / REACH) * (X1 - X0) / 2;
  const el = layer(root, "mass plot", `
    <line class="rail" x1="${X0}" x2="${X1}" y1="${Y}" y2="${Y}"/>
    ${[-8, -4, 4, 8].map((v) => `<line class="grid" x1="${x(v)}" x2="${x(v)}" y1="${Y - 10}" y2="${Y + 10}"/>`).join("")}
    <line class="base" x1="${x(0)}" x2="${x(0)}" y1="${Y - 24}" y2="${Y + 24}"/>
    <text x="${x(0)}" y="${Y + 62}" text-anchor="middle">0</text>
    <text x="${X1}" y="${Y + 62}" text-anchor="end">position p</text>
    <circle data-id="mass" r="30" cy="${Y}"/>`);
  const mass = el.querySelector("[data-id=mass]");
  const eq = label(el, tex(MODEL), 960, 770, { cls: "model" });
  gsap.set(eq, { autoAlpha: 0 });
  const n = Math.round(SECONDS / consts.h);
  const { pos } = simulate({ h: consts.h, T: n }, [4, 1.2], [-8, 0], {}, null, 0);
  const at = (p) => mass.setAttribute("cx", x(p >= 1 ? 0 : pos[Math.round(p * (n - 1))]));
  let tween = null;

  return {
    to(state, ctx) {
      const entered = presence(el, !!state, ctx) && !!state;
      if (!state) { tween?.kill(); return; }
      tw(eq, { autoAlpha: state.eq ? 1 : 0, y: state.eq ? 770 : 790 }, ctx, { duration: 0.6 });
      if (!entered) return;
      tween?.kill();
      // Entering from behind shows the mass at rest instead of playing the motion again.
      const play = ctx.animate && ctx.dir > 0 && !state.eq;
      at(play ? 0 : 1);
      const prog = { p: 0 };
      if (play) tween = gsap.to(prog, { p: 1, duration: PLAY, delay: 0.9, ease: "none", onUpdate: () => at(prog.p) });
    },
  };
}
