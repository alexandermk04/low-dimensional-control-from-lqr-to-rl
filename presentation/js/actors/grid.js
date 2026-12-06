// The seven LQR solvers as a map: what they know about the system (columns) against how they
// find the gain (rows). State: { cols, dim } = number of columns shown, indices of faded columns.

import { presence, tw } from "../stage.js";

const gsap = window.gsap;
const COLS = ["True model", "Identified model (N4SID)", "No model"];
const ROWS = [
  { name: "Direct solution", cells: [null, ["IdD", "N4SID + DARE"], null] },
  { name: "Full-rank policy gradient", cells: [["TrP", "Model-based PG"], ["IdP", "N4SID + model-based PG"], ["MfN", "Model-free natural PG"]] },
  { name: "Low-rank proximal step<br>(S-PI)", low: true, cells: [["TrS", "S-PI"], ["IdS", "N4SID + S-PI"], ["MfS", "Model-free S-PI"]] },
];

export function gridActor(root) {
  const el = document.createElement("div");
  el.className = "layer solver-map";
  el.innerHTML = `<div class="map"><div></div>${COLS.map((c, j) => `<div class="col-head" data-col="${j}">${c}</div>`).join("")}
    ${ROWS.map((r) => `<div class="row-head">${r.name}</div>${r.cells.map((c, j) => c
      ? `<div class="cell${r.low ? " low" : ""}" data-col="${j}"><b>${c[0]}</b><span>${c[1]}</span></div>`
      : `<div data-col="${j}"></div>`).join("")}`).join("")}</div>`;
  root.appendChild(el);
  const cols = [0, 1, 2].map((j) => [...el.querySelectorAll(`[data-col="${j}"]`)]);
  gsap.set(cols.flat(), { autoAlpha: 0 });
  return {
    to(state, ctx) {
      presence(el, !!state, ctx);
      if (!state) return;
      cols.forEach((c, j) => tw(c, { autoAlpha: j < state.cols ? (state.dim?.includes(j) ? 0.3 : 1) : 0, y: j < state.cols ? 0 : 14 }, ctx, { duration: 0.5 }));
    },
  };
}
