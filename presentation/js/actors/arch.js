// Actor architectures of the PPO variants, drawn as in thesis Fig. A.1
// (thesis/figures/ppo-architectures.tex): one bar per layer, its height following the layer width.
// State: { rows: number of visible architectures, focus: index of the emphasised one or null }

import { presence, tw } from "../stage.js";
import { layer, label, tex } from "./util.js";

// Columns in the units of the TikZ figure: input, encoder 1-3, latent, head, actor 1-2, output.
const COL = { in: 0, a: 1.25, b: 2.35, c: 3.45, z: 4.75, h: 6.0, p: 7.25, q: 8.45, out: 9.85 };
const cx = (c) => 540 + COL[c] * 118;
// Bar heights in px (TikZ: 1.5, 1.8, 1.45, 0.85, 0.3, 1.25 cm).
const HEIGHT = { in: 51, 512: 61, 256: 49, 64: 29, z: 10, out: 43 };
const W = 20;
export const rowY = (i) => 378 + i * 100;

const T = "trained", F = "frozen", X = "fixed";
// layers: [column, kind, size label, height key]; edge: label above the link that enters `at`.
export const ROWS = [
  { key: "ppo_linear", abbr: "Lin", name: "Linear PPO", layers: [], edge: { at: "out", tex: "W = -K" } },
  { key: "ppo_mlp", abbr: "MLP", name: "Fully-connected PPO", layers: [["p", T, "64", 64], ["q", T, "64", 64]] },
  { key: "ppo_encoder", abbr: "StE", name: "State encoder + PPO",
    layers: [["z", F, String.raw`\hat n`, "z"], ["p", T, "64", 64], ["q", T, "64", 64]],
    edge: { at: "z", tex: String.raw`\hat C^{\top}\ \text{(N4SID)}` } },
  { key: "ppo_encoder_scalable", abbr: "ScE", name: "Scalable encoder + PPO",
    layers: [["a", F, "512", 512], ["b", F, "256", 256], ["z", F, "2", "z"], ["h", F, "64", 64], ["p", T, "64", 64], ["q", T, "64", 64]] },
  { key: "ppo_bottleneck", abbr: "OrB", name: "Bottleneck PPO",
    layers: [["a", T, "512", 512], ["b", T, "256", 256], ["c", T, "256", 256], ["z", X, "2", "z"], ["p", T, "64", 64], ["q", T, "64", 64]],
    edge: { at: "z", tex: String.raw`U_{\mathrm b}^{\top}` } },
  { key: "ppo_fc_extractor", abbr: "FcE", name: "FC-Extractor + PPO",
    layers: [["a", T, "512", 512], ["b", T, "256", 256], ["c", T, "256", 256], ["p", T, "64", 64], ["q", T, "64", 64]] },
];

const bar = (x, y, h, cls) =>
  `<rect class="unit is-${cls}" x="${x - W / 2}" y="${y - h / 2}" width="${W}" height="${h}" rx="${Math.min(7, h / 2)}"/>`;

function rowSVG(row, y) {
  const nodes = [["in", "io", "", "in"], ...row.layers, ["out", "io", "", "out"]];
  let s = `<text class="name" x="196" y="${y + 8}">${row.name}</text>`;
  nodes.forEach(([c, kind, size, hk], k) => {
    if (k > 0) s += `<path class="link" marker-end="url(#arrow-arch)" d="M${cx(nodes[k - 1][0]) + W / 2 + 4},${y} L${cx(c) - W / 2 - 5},${y}"/>`;
    s += bar(cx(c), y, HEIGHT[hk], kind);
    if (size && !size.startsWith("\\")) s += `<text class="cap" x="${cx(c)}" y="${y + HEIGHT[512] / 2 + 21}">${size}</text>`;
  });
  return s;
}

export function archActor(root) {
  const captions = [["in", "observation"], ["b", "encoder"], ["z", "latent state"], ["out", "action"]]
    .map(([c, t]) => `<text class="cap" x="${cx(c)}" y="300">${t}</text>`).join("") +
    `<text class="cap" x="${(cx("p") + cx("q")) / 2}" y="300">actor</text>`;
  const el = layer(root, "arch", `
    <defs><marker id="arrow-arch" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M0,0.8 L10,5 L0,9.2 z" fill="#0B2A3F"/></marker></defs>
    ${captions}
    ${ROWS.map((row, i) => `<g data-row="${i}">${rowSVG(row, rowY(i))}</g>`).join("")}`);

  // Everything that belongs to a row: its SVG group and its math labels.
  const parts = ROWS.map((row, i) => {
    const own = [el.querySelector(`[data-row="${i}"]`)];
    const y = rowY(i);
    if (row.edge) {
      const chain = ["in", ...row.layers.map((l) => l[0]), "out"];
      const from = chain[chain.indexOf(row.edge.at) - 1];
      own.push(label(el, tex(row.edge.tex), (cx(from) + cx(row.edge.at)) / 2, y - 26, { cls: "small" }));
    }
    row.layers.filter((l) => l[2].startsWith("\\")).forEach((l) =>
      own.push(label(el, tex(l[2]), cx(l[0]), y + HEIGHT[512] / 2 + 13, { cls: "small" })));
    return own;
  });
  window.gsap.set(parts.flat(), { autoAlpha: 0 });

  return {
    to(state, ctx) {
      presence(el, !!state, ctx);
      if (!state) return;
      parts.forEach((own, i) => {
        const alpha = i >= state.rows ? 0 : state.focus == null || state.focus === i ? 1 : 0.3;
        tw(own, { autoAlpha: alpha }, ctx, { duration: 0.6 });
      });
    },
  };
}
