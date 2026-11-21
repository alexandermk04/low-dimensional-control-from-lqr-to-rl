// The camera environment as a schematic (thesis Fig. 5.4 and 5.5): on the left the mass on its
// rail under the half-circle of thrusters, with one thrust and the part of it that acts along the
// rail; on the right the observation, two stacked 96 × 96 frames rendered by the camera port.
// State: {}

import { presence } from "../stage.js";
import { layer, label, tex } from "./util.js";
import { frame } from "../camera.js";

const C = { x: 560, y: 820 }, R = 300, RAIL = [150, 970];
const SHOWN = 33;                                   // every eighth of the 256 thrusters is drawn
const FRAME = 360, BACK = { x: 1190, y: 390 }, SHIFT = 78;

export function setupActor(root) {
  const thrusters = Array.from({ length: SHOWN }, (_, k) => {
    const a = Math.PI * (k * 8) / 256, x = C.x + R * Math.cos(a), y = C.y - R * Math.sin(a);
    return `<rect class="${k * 8 === 128 ? "thruster idle" : "thruster"}" x="-13" y="-7" width="26" height="14" rx="3"
      transform="translate(${x},${y}) rotate(${-(a * 180) / Math.PI})"/>`;
  }).join("");
  const a = Math.PI / 4, L = 190, tip = { x: C.x + L * Math.cos(a), y: C.y - L * Math.sin(a) };
  const el = layer(root, "setup", `
    <defs>
      <marker id="setup-push" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0.8 L10,5 L0,9.2 z" fill="#1D5C8A"/></marker>
      <marker id="setup-act" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0.8 L10,5 L0,9.2 z" fill="#00768A"/></marker>
    </defs>
    <path class="ring" d="M${C.x + R},${C.y} A${R},${R} 0 0 0 ${C.x - R},${C.y}"/>
    ${thrusters}
    <line class="rail" x1="${RAIL[0]}" x2="${RAIL[1]}" y1="${C.y}" y2="${C.y}"/>
    <line class="drop" x1="${tip.x}" y1="${tip.y}" x2="${tip.x}" y2="${C.y}"/>
    <line class="push" x1="${C.x}" y1="${C.y}" x2="${tip.x}" y2="${tip.y}" marker-end="url(#setup-push)"/>
    <line class="act" x1="${C.x}" y1="${C.y}" x2="${tip.x}" y2="${C.y}" marker-end="url(#setup-act)"/>
    <circle class="dot" cx="${C.x}" cy="${C.y}" r="24"/>`);
  label(el, "256 thrusters on a half-circle", C.x, C.y - R - 52, { cls: "small" });
  label(el, "rail", RAIL[0], C.y - 30, { cls: "small", ax: 0 });
  label(el, "mass", C.x - 40, C.y + 48, { cls: "small", ax: -100 });
  label(el, tex("(v_k)_i"), (C.x + tip.x) / 2 - 22, (C.y + tip.y) / 2 - 26, { cls: "push-name", ax: -100 });
  label(el, tex(String.raw`b_i\,(v_k)_i`), (C.x + tip.x) / 2 + 12, C.y + 44, { cls: "act-name" });

  // Two consecutive frames, the newer one in front.
  const shots = [{ p: -9.5, x: BACK.x, y: BACK.y, name: "frame k − 1" }, { p: -8, x: BACK.x + SHIFT, y: BACK.y + SHIFT, name: "frame k" }];
  shots.forEach((s, i) => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 96;
    canvas.className = "shot";
    Object.assign(canvas.style, { left: `${s.x}px`, top: `${s.y}px`, width: `${FRAME}px`, height: `${FRAME}px` });
    const g = canvas.getContext("2d"), img = g.createImageData(96, 96), gray = frame(s.p);
    for (let k = 0; k < gray.length; k++) { img.data[4 * k] = img.data[4 * k + 1] = img.data[4 * k + 2] = gray[k]; img.data[4 * k + 3] = 255; }
    g.putImageData(img, 0, 0);
    el.appendChild(canvas);
    if (i === 0) label(el, s.name, s.x, s.y - 26, { cls: "small", ax: 0 });
    else label(el, s.name, s.x + FRAME, s.y + FRAME + 28, { cls: "small", ax: -100 });
  });
  label(el, "observation: two stacked 96 × 96 frames", BACK.x + (FRAME + SHIFT) / 2, C.y + 105, { cls: "small" });
  label(el, "actuation: only the part along the rail acts", C.x, C.y + 105, { cls: "small" });

  return { to(state, ctx) { presence(el, !!state, ctx); } };
}
