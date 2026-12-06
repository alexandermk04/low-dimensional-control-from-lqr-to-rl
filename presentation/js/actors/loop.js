// The modified loop (thesis Fig. 2.1) as a persistent actor.
// State: {
//   inflated: bool, size: "small" | "medium" | "large" | "pixel",
//   noise: ["m", "c", "p", "d"]   entry points shown so far, the last one named,
//   weights: bool                 where the cost weights act,
//   policy: bool                  the controller is a PPO actor,
//   camera: bool                  lift and projection are the camera and the thruster ring,
// }

import { presence, tw } from "../stage.js";
import { layer, label, tex, ARROW } from "./util.js";

const gsap = window.gsap;

export const SIZES = { base: [2, 1], small: [10, 5], medium: [50, 25], large: [200, 100], pixel: [18432, 256] };

// Geometry in stage coordinates.
const YP = 385, YC = 815;                       // centre lines of plant and controller
const BOX = { x: 760, w: 400, h: 110 };
const U2 = [360, 450], U1 = [1470, 1560];       // x-extent of projection and lift
const XL = 220, XR = 1700;                      // vertical wires
export const CONTROLLER = { x: BOX.x, y: YC - BOX.h / 2, w: BOX.w, h: BOX.h };

// Where each noise channel enters the loop.
export const NOISE = {
  m: { x: XR, y: 700, name: "measurement noise", ax: -100, dx: -30 },
  c: { x: XL, y: 700, name: "control noise", ax: 0, dx: 30 },
  p: { x: 960, y: YP - BOX.h / 2, name: "parametric uncertainty", ax: -50, dx: 0, dy: -40 },
  d: { x: 1250, y: YP, name: "external disturbance", ax: -50, dx: 50, dy: 62 },
};

// Half-height of a trapezoid edge for a dimension: logarithmic, so pixel still fits.
const half = (d) => 16 + 30 * Math.log10(Math.max(d, 1));
const trapU2 = (dout) => `M${U2[0]},${YP - half(dout)} L${U2[0]},${YP + half(dout)} L${U2[1]},${YP + 14} L${U2[1]},${YP - 14} Z`;
const trapU1 = (din) => `M${U1[0]},${YP - 20} L${U1[0]},${YP + 20} L${U1[1]},${YP + half(din)} L${U1[1]},${YP - half(din)} Z`;

export function loopActor(root) {
  const el = layer(root, "loop", `
    <defs>${ARROW}</defs>
    <path class="wire" marker-end="url(#arrow)" d="M${BOX.x + BOX.w},${YP} L${XR},${YP} L${XR},${YC} L${BOX.x + BOX.w + 4},${YC}"/>
    <path class="wire" marker-end="url(#arrow)" d="M${BOX.x},${YC} L${XL},${YC} L${XL},${YP} L${BOX.x - 4},${YP}"/>
    <path class="wire" data-id="in1" marker-end="url(#arrow)" d="M${U1[0] - 60},${YP} L${U1[0] - 3},${YP}"/>
    <path class="wire" data-id="in2" marker-end="url(#arrow)" d="M${U2[0] - 60},${YP} L${U2[0] - 3},${YP}"/>
    <path class="trap" data-id="u2" d="${trapU2(1)}"/>
    <path class="trap" data-id="u1" d="${trapU1(2)}"/>
    <rect class="card-shape" x="${BOX.x}" y="${YP - BOX.h / 2}" width="${BOX.w}" height="${BOX.h}" rx="14"/>
    <rect class="card-shape ctrl" x="${BOX.x}" y="${YC - BOX.h / 2}" width="${BOX.w}" height="${BOX.h}" rx="14"/>
    ${Object.entries(NOISE).map(([k, n]) => `<g class="inj" data-inj="${k}"><circle cx="${n.x}" cy="${n.y}" r="17"/></g>`).join("")}`);
  const q = (id) => el.querySelector(`[data-id="${id}"]`);
  const u1 = q("u1"), u2 = q("u2");

  label(el, tex("x_{k+1} = A x_k + B u_k"), 960, YP);
  label(el, "double integrator", 960, YP + 82, { cls: "small" });
  const capCtrl = label(el, "controller", 960, YC + 82, { cls: "small" });
  const capActor = label(el, "actor, trained by PPO", 960, YC + 82, { cls: "small" });
  const ctrl = {
    plain: label(el, tex("u_k = -K x_k"), 960, YC),
    inflated: label(el, tex("v_k = -K y_k"), 960, YC),
    policy: label(el, tex(String.raw`v_k = \pi_\theta(y_k)`), 960, YC),   // deterministic: the mean action is evaluated
  };
  const lx = label(el, tex("x_k"), 1430, YP - 34);
  const lu = label(el, tex("u_k"), 490, YP - 34);
  const ly = label(el, tex(String.raw`y_k \in \mathbb{R}^{d_{\mathrm{in}}}`), XR - 24, 600, { ax: -100 });
  const lv = label(el, tex(String.raw`v_k \in \mathbb{R}^{d_{\mathrm{out}}}`), XL + 24, 600, { ax: 0 });
  const capU1 = label(el, `lift ${tex("U_1")}`, (U1[0] + U1[1]) / 2, YP, { cls: "small" });
  const capU2 = label(el, `projection ${tex("U_2")}`, (U2[0] + U2[1]) / 2, YP, { cls: "small" });
  const capCam = label(el, "camera, 2 × 96 × 96", (U1[0] + U1[1]) / 2, YP, { cls: "small" });
  const capThr = label(el, "256 thrusters", (U2[0] + U2[1]) / 2, YP, { cls: "small" });
  const wQ = label(el, tex(String.raw`\tilde Q = I_{d_{\mathrm{in}}}`), XR - 24, 690, { ax: -100, cls: "weight" });
  const wR = label(el, tex(String.raw`\tilde R = I_{d_{\mathrm{out}}}`), XL + 24, 690, { ax: 0, cls: "weight" });
  const inj = Object.fromEntries(Object.entries(NOISE).map(([k, n]) => [k, [
    el.querySelector(`[data-inj="${k}"]`),
    label(el, n.name, n.x + n.dx, n.y + (n.dy || 0), { cls: "small noise-name", ax: n.ax }),
  ]]));
  const inflatedOnly = [u1, u2, q("in1"), q("in2"), ly, lv];
  gsap.set([...inflatedOnly, capU1, capU2, capCam, capThr, capActor, wQ, wR, ctrl.inflated, ctrl.policy, ...Object.values(inj).flat()], { autoAlpha: 0 });

  return {
    to(state, ctx) {
      presence(el, !!state, ctx);
      if (!state) return;
      const on = !!state.inflated, cam = !!state.camera;
      const [din, dout] = SIZES[on ? state.size : "base"];
      const which = state.policy ? "policy" : on ? "inflated" : "plain";
      tw(inflatedOnly, { autoAlpha: on ? 1 : 0 }, ctx);
      for (const [k, node] of Object.entries(ctrl)) tw(node, { autoAlpha: k === which ? 1 : 0 }, ctx);
      tw(capCtrl, { autoAlpha: state.policy ? 0 : 1 }, ctx);
      tw(capActor, { autoAlpha: state.policy ? 1 : 0 }, ctx);
      tw(lx, { x: on ? (BOX.x + BOX.w + U1[0]) / 2 - 20 : 1430 }, ctx);
      tw(lu, { x: on ? (U2[1] + BOX.x) / 2 : 490 }, ctx);
      tw(u1, { attr: { d: trapU1(on ? din : 2) } }, ctx);
      tw(u2, { attr: { d: trapU2(on ? dout : 1) } }, ctx);
      const y1 = YP + half(on ? din : 2) + 30, y2 = YP + half(on ? dout : 1) + 30;
      tw([capU1, capCam], { y: y1 }, ctx);
      tw([capU2, capThr], { y: y2 }, ctx);
      tw(capU1, { autoAlpha: on && !cam ? 1 : 0 }, ctx); tw(capCam, { autoAlpha: on && cam ? 1 : 0 }, ctx);
      tw(capU2, { autoAlpha: on && !cam ? 1 : 0 }, ctx); tw(capThr, { autoAlpha: on && cam ? 1 : 0 }, ctx);
      tw([wQ, wR], { autoAlpha: state.weights ? 1 : 0 }, ctx);
      const noise = state.noise || [];
      // A channel is named when it is introduced; afterwards only its entry point stays.
      for (const [k, [dot, name]] of Object.entries(inj)) {
        const i = noise.indexOf(k);
        tw(dot, { autoAlpha: i < 0 ? 0 : 1 }, ctx, { duration: 0.5 });
        tw(name, { autoAlpha: i >= 0 && i === noise.length - 1 ? 1 : 0 }, ctx, { duration: 0.5 });
      }
    },
  };
}
