// The Position-Velocity Encoder + PPO (thesis Sec. 5.2.2) in the style of the architecture figure:
// each of the two frames passes the same frozen CNN to a 5-dimensional position; the velocity is the
// scaled difference of the two; position and velocity form the latent state of the trained actor.
// State: {}

import { presence } from "../stage.js";
import { layer, label, tex } from "./util.js";
import { frame } from "../camera.js";

const Y = [440, 730], FX = 150, FS = 160, CNN = [390, 700], PH = 790, LAT = { x: 1090, v: 520, p: 650 };
const ACT = [1360, 1490], OUT = 1660, YA = 585, W = 20;

const bar = (x, y, h, cls) => `<rect class="unit is-${cls}" x="${x - W / 2}" y="${y - h / 2}" width="${W}" height="${h}" rx="${Math.min(7, h / 2)}"/>`;
const link = (x0, y0, x1, y1) => `<path class="link" marker-end="url(#arrow-pve)" d="M${x0},${y0} C${(x0 + x1) / 2},${y0} ${(x0 + x1) / 2},${y1} ${x1},${y1}"/>`;

export function pveActor(root) {
  const el = layer(root, "arch pve", `
    <defs><marker id="arrow-pve" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M0,0.8 L10,5 L0,9.2 z" fill="#0B2A3F"/></marker></defs>
    ${Y.map((y) => `
      ${link(FX + FS + 6, y, CNN[0] - 6, y)}
      <path class="unit is-frozen" d="M${CNN[0]},${y - 80} L${CNN[1]},${y - 26} L${CNN[1]},${y + 26} L${CNN[0]},${y + 80} Z" stroke-linejoin="round"/>
      ${link(CNN[1] + 6, y, PH - W / 2 - 6, y)}
      ${bar(PH, y, 26, "frozen")}`).join("")}
    ${link(PH + W / 2 + 4, Y[0], LAT.x - W / 2 - 6, LAT.v - 4)}
    ${link(PH + W / 2 + 4, Y[1], LAT.x - W / 2 - 6, LAT.v + 4)}
    ${link(PH + W / 2 + 4, Y[1], LAT.x - W / 2 - 6, LAT.p)}
    ${bar(LAT.x, LAT.v, 26, "frozen")}${bar(LAT.x, LAT.p, 26, "frozen")}
    ${link(LAT.x + W / 2 + 4, LAT.v, ACT[0] - W / 2 - 6, YA - 6)}
    ${link(LAT.x + W / 2 + 4, LAT.p, ACT[0] - W / 2 - 6, YA + 6)}
    ${bar(ACT[0], YA, 56, "trained")}${link(ACT[0] + W / 2 + 4, YA, ACT[1] - W / 2 - 6, YA)}${bar(ACT[1], YA, 56, "trained")}
    ${link(ACT[1] + W / 2 + 4, YA, OUT - W / 2 - 6, YA)}${bar(OUT, YA, 80, "io")}
    ${[["two frames", FX + FS / 2], ["CNN encoder", (CNN[0] + CNN[1]) / 2], ["position", PH], ["latent state", LAT.x], ["actor", (ACT[0] + ACT[1]) / 2], ["action", OUT]]
      .map(([t, x]) => `<text class="cap" x="${x}" y="300">${t}</text>`).join("")}
    <text class="cap" x="${(CNN[0] + CNN[1]) / 2}" y="${(Y[0] + Y[1]) / 2 + 8}">same weights for both frames</text>
    ${[[ACT[0], "64"], [ACT[1], "64"], [OUT, "256"]].map(([x, t]) => `<text class="cap" x="${x}" y="${YA + 76}">${t}</text>`).join("")}`);

  // The two frames of one observation, rendered by the camera port.
  [[-9.5, "frame k − 1"], [-8, "frame k"]].forEach(([p, name], i) => {
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = 96;
    canvas.className = "shot";
    Object.assign(canvas.style, { left: `${FX}px`, top: `${Y[i] - FS / 2}px`, width: `${FS}px`, height: `${FS}px` });
    const g = canvas.getContext("2d"), img = g.createImageData(96, 96), gray = frame(p);
    for (let k = 0; k < gray.length; k++) { img.data[4 * k] = img.data[4 * k + 1] = img.data[4 * k + 2] = gray[k]; img.data[4 * k + 3] = 255; }
    g.putImageData(img, 0, 0);
    el.appendChild(canvas);
    label(el, name, FX + FS / 2, Y[i] + FS / 2 + 30, { cls: "small" });
    label(el, tex(i ? String.raw`\hat p_k` : String.raw`\hat p_{k-1}`), PH, Y[i] - 46, { cls: "small" });
  });
  label(el, tex(String.raw`\alpha\,(\hat p_k - \hat p_{k-1})`), LAT.x, LAT.v - 48, { cls: "small" });
  label(el, tex(String.raw`\hat p_k`), LAT.x, LAT.p + 46, { cls: "small" });

  return { to(state, ctx) { presence(el, !!state, ctx); } };
}
