// The defense deck (specs.md §8.1): every click step ("beat") of the talk, in order.
// A beat declares headline, annotation, chip and the state of each visible actor; the stage
// (stage.js) tweens from one beat to the next.

import { createStage } from "./stage.js";
import { NOTES } from "./notes.js";
import { titleActor } from "./actors/title.js";
import { loopActor, SIZES } from "./actors/loop.js";
import { portalActor } from "./actors/portal.js";
import { gridActor } from "./actors/grid.js";
import { archActor, ROWS, rowY } from "./actors/arch.js";
import { tagsActor } from "./actors/tags.js";
import { paramsActor, ORDER, barX, shownAt, TAG_Y } from "./actors/params.js";
import { plotActor, fit, span } from "./actors/plot.js";
import { listActor } from "./actors/list.js";
import { simActor } from "./actors/sim.js";
import { replayActor } from "./actors/replay.js";
import { massActor } from "./actors/mass.js";
import { calloutActor } from "./actors/callout.js";
import { setupActor } from "./actors/setup.js";
import { overviewActor } from "./actors/overview.js";
import { bowtieActor } from "./actors/bowtie.js";
import { agendaActor } from "./actors/agenda.js";
import { rangeActor } from "./actors/range.js";
import { pveActor } from "./actors/pve.js";
import { asideActor } from "./actors/aside.js";
import { walkersActor } from "./actors/walkers.js";
import { flowActor } from "./actors/flow.js";
import { clipActor } from "./actors/clip.js";
import { checkRender } from "./camera.js";

const R = String.raw;
const math = (el) => window.renderMathInElement(el, {
  delimiters: [{ left: "\\(", right: "\\)", display: false }], throwOnError: false,
});
const int = (n) => Math.round(n).toLocaleString("en-US");
const DATA = ["constants", "lqr_true", "lqr_identified", "lqr_true_noise", "lqr_noise", "rl_sizes", "rl_noise",
  "pixel_solvers", "perception", "perception_noise"];
const PART_NAMES = { B: "Basics", I: "Part I · LQR Solvers", II: "Part II · Reinforcement Learning",
  III: "Part III · Perception", C: "Conclusions", X: "Backup" };
const LEVELS = ["none", "weak", "standard", "strong", "divergent"];
const INK = "#0B2A3F", DEEP = "#1D5C8A", BUOY = "#F2A33A", TUHH_INK = "#00768A";
const RQ = "How does enforcing low-dimensional structures in controllers for embodied agents affect their performance and robustness to noise?";

async function main() {
  const D = Object.fromEntries(await Promise.all(DATA.map(async (n) => [n, await (await fetch(`data/${n}.json`)).json()])));
  const world = document.querySelector("#world");
  const actors = {
    title: titleActor(world),
    loop: loopActor(world),
    portal: portalActor(world),
    grid: gridActor(world),
    arch: archActor(world),
    params: paramsActor(world, D.rl_sizes),
    plot: plotActor(world),
    plot2: plotActor(world),
    sim: simActor(world, D.constants),
    mass: massActor(world, D.constants),
    setup: setupActor(world),
    replay: replayActor(world),
    callout: calloutActor(world, math),
    list: listActor(world, math),
    tags: tagsActor(world, [{ key: "baseline", abbr: "Baseline" }, ...ROWS]),
    overview: overviewActor(world, math),
    bowtie: bowtieActor(world),
    agenda: agendaActor(world, math),
    range: rangeActor(world),
    pve: pveActor(world),
    aside: asideActor(world, math),
    walkers: walkersActor(world),
    flow: flowActor(world, math),
    flow2: flowActor(world, math),
    clip: clipActor(world, math),
  };

  // --- helpers ----------------------------------------------------------------------------------
  const beats = [];
  let scene = {};
  /** Start a scene: its part, its name in the jump grid, its speaker notes (a key of NOTES) and what all its beats share. */
  let openTopic = null;   // the backup topic that the following scenes belong to (see BACKUP)
  const start = (part, name, note, common = {}) => { scene = { part, scene: name, note: (NOTES[note] ?? []).join("\n"), topic: openTopic, ...common }; };
  const beat = (b = {}) => beats.push({ ...scene, ...b });
  const meta = (d) => Object.fromEntries(d.solvers.map((s) => [s.key, s]));
  const stable = (c) => (c?.runs && c.stable < c.runs ? `Stable ${c.stable}/${c.runs}` : "");
  /** Box marks for solver keys; cellOf(key) gives the box-plot cell. */
  const boxes = (m, keys, cellOf, { labels = true, slot0 = 0 } = {}) => keys.filter((k) => cellOf(k)?.box).map((k) => ({
    id: k, slot: slot0 + keys.indexOf(k), color: m[k].color, label: labels ? m[k].label : "", cell: cellOf(k), note: stable(cellOf(k)),
  }));
  const tight = (values) => { const lo = Math.min(...values), hi = Math.max(...values), p = (hi - lo) * 0.15 || 1; return { kind: "linear", domain: [lo - p, hi + p] }; };
  const slotX = (i, n) => 317 + (i + 0.5) * (1476 / n);
  const tagsAt = (keys) => Object.fromEntries(keys.map((k, i) => [k, { x: slotX(i, keys.length), y: TAG_Y, ax: -50, alpha: 1 }]));
  const eq = (id, items, shown) => ({ id, kind: "equations", items, shown });
  // Names of the y-axes (SVG text at the top of the axis, specs.md §3.4).
  const it = (s) => `<tspan font-style="italic">${s}</tspan>`;
  const SUB = `Suboptimality ${it("S")}`, KAPPA = `Relative degradation ${it("κ")}`;
  const ABS = `Absolute degradation ${it("ΔĴ / Ĵ")}<tspan dy="-10" font-size="17">*</tspan>`;
  const R2 = (what) => `${it("R")}<tspan dy="-10" font-size="17">2</tspan><tspan dy="10"> of the ${what}</tspan>`;
  const CONTROL_NOISE = R`\(\tilde{v}_k = (\mathbf{1}_{d_{\mathrm{out}}} + n^{\mathrm{c}}_k) \odot v_k,\quad n^{\mathrm{c}}_k \sim \mathcal{N}(0, \sigma_{\mathrm{c}}^2 I_{d_{\mathrm{out}}})\)`;
  const AT = "at <i>divergent</i>, <i>large</i> inflation; one value per seed";
  const HYPOTHESIS = { kicker: "Hypothesis", html: "Low-dimensional controllers are less affected by measurement noise" };

  // ================================================================================== BASICS ====
  start("B", "Title", "title", { route: false });
  beat({ actors: { title: {} } });

  start("B", "Motivation", "motivation");
  // McGeer's passive walker (thesis Sec. 2.4), then, one click later, a humanoid falling at its debut. Media in assets/motivation/.
  const walkerItems = [
    { id: "walker", kind: "image", src: "assets/motivation/passive-walker.gif", name: "Passive dynamic walker (McGeer)", year: "1990",
      credit: "Animation: Stpedraz, Wikimedia Commons, CC BY-SA 4.0" },
    { id: "aidol", kind: "video", src: "assets/motivation/humanoid-fall.mp4", name: "AIdol by Idol, Moscow", year: "2025",
      credit: "Video: The Associated Press, footage Moscow News Agency, 11 Nov. 2025" },
  ];
  const walkers = (shown) => ({ walkers: { items: walkerItems, shown } });
  beat({ actors: walkers(1) });
  beat({ actors: walkers(2) });
  beat({ headline: "Size alone does not define a controller's abilities", actors: walkers(2) });
  // The cards clear before the question rises, so they never run through the text.
  beat({ headline: "This leads to our research question", transition: "clear", actors: { callout: { kicker: "", html: RQ, cls: "rq" } } });

  start("B", "LQR", "lqr", { headline: "LQR gives the optimal linear controller for a linear system" });
  const lqr = [
    { html: R`\(x_{k+1} = A x_k + B u_k, \qquad u_k = -K x_k\)` },
    { html: `<span class="statement">Widely used since Kalman (1960)</span>` },
    { html: R`\(\displaystyle J(x_0, K) = \sum_{k=0}^{\infty} x_k^\top Q\, x_k + u_k^\top R\, u_k\)` },
    { html: R`<span class="statement">Optimal gain can be computed from \(A, B, Q, R\) directly</span>` },
  ];
  for (let n = 1; n <= lqr.length; n++) beat({ actors: { list: eq("lqr", lqr, n) } });

  start("B", "Low-dimensional dynamics", "bio", { headline: "Underlying system dynamics are often low-dimensional" });
  beat({ actors: { bowtie: { example: 0 } } });
  beat({ actors: { bowtie: { example: 1 } } });

  start("B", "The double integrator", "di", { headline: "The double integrator" });
  beat({ actors: { mass: {} } });
  beat({ actors: { mass: { eq: true } } });

  start("B", "The inflated loop", "inflate");
  beat({ headline: "LQR controls the double integrator with a static linear feedback", actors: { loop: { inflated: false } } });
  // Schematic only: the trapezoids of large inflation, without numbers.
  beat({ headline: "The controller only sees the inflated observation and acts in a higher dimension",
    actors: { loop: { inflated: true, size: "large" } } });

  start("B", "Agenda", "agenda", { headline: "What we will look at today" });
  const parts = [
    { kicker: "Part I", title: "LQR solvers", html: R`\(v_k = -K y_k\)` },
    { kicker: "Part II", title: "Reinforcement learning", html: R`\(v_k = \pi_\theta(y_k)\)` },
    { kicker: "Part III", title: "Visual reinforcement learning", html: R`\(v_k = \pi_\theta(\text{camera frames})\)` },
  ];
  parts.forEach((_, i) => beat({ actors: { agenda: { items: parts, shown: i + 1 } } }));

  start("B", "Noise channels", "noiseChannels", { headline: "Noise is applied to the loop at four points" });
  const channels = [
    ["m", R`\(y_k = U_1 x_k + n^{\mathrm{m}}_k,\quad n^{\mathrm{m}}_k \sim \mathcal{N}(0, \sigma_{\mathrm{m}}^2 I_{d_{\mathrm{in}}})\)`],
    ["c", CONTROL_NOISE],
    ["p", R`\(x_{k+1} = (A + \Delta^{A}_k)\, x_k + (B + \Delta^{B}_k)\, U_2 \tilde{v}_k,\quad (\Delta_k)_{ij} \sim \mathcal{N}(0, \sigma_{\mathrm{p}}^2)\)`],
    ["d", R`\(n^{\mathrm{d}}_k = \sigma_{\mathrm{d}} \sin(0.01\,k)\, e_1\), added to the position`],
  ];
  channels.forEach(([, tex], i) => beat({ annotation: tex,
    actors: { loop: { inflated: true, size: "large", noise: channels.slice(0, i + 1).map((c) => c[0]) } } }));

  start("B", "Noise intensities", "intensities");
  beat({
    headline: R`Each intensity raises the cost of the optimal gain by a fixed factor \(\kappa_\ell\)`,
    annotation: R`\(\hat J_T(K^{*}; c_\ell) = \kappa_\ell\, \hat J_T(K^{*}; \varnothing)\), calibrated on <i>base</i> inflation`,
    actors: { plot: { frame: { x0: 420, x1: 1500 }, y: { kind: "linear", domain: [0, 11], ticks: [0, 1, 5, 10], label: `Cost factor ${it("κ")}` }, slots: 4,
      ref: { y: 1, label: "" }, stagger: 0.38,
      marks: ["weak", "standard", "strong", "divergent"].map((lv) => ({
        id: lv, color: BUOY, value: D.constants.kappa_targets[lv], label: lv, text: `× ${D.constants.kappa_targets[lv]}` })) } },
  });

  const EQUALLY = "We weigh position, velocity and control effort equally";
  start("B", "Cost weights", "weights", { headline: EQUALLY });
  beat({ annotation: R`\(\tilde Q\) acts on the noise-free observation, \(\tilde R\) on the control after the noise`,
    actors: { loop: { inflated: true, size: "large", weights: true } } });
  // The loop and its annotation clear together before the stage cost arrives.
  beat({ transition: "clear", actors: { list: eq("stage", [{ html: R`\(\begin{aligned}
    J_T &= \sum_{k=0}^{T-1} y_k^\top \tilde Q\, y_k + \tilde v_k^\top \tilde R\, \tilde v_k \\[4pt]
        &= \sum_{k=0}^{T-1} \lVert y_k \rVert_2^2 + \lVert \tilde v_k \rVert_2^2 && \tilde Q = I,\ \tilde R = I \\[4pt]
        &= \sum_{k=0}^{T-1} \lVert x_k \rVert_2^2 + \lVert \tilde v_k \rVert_2^2 && y_k = U_1 x_k,\ U_1^\top U_1 = I
  \end{aligned}\)` }]) } });

  start("B", "Metrics", "metrics", { headline: "How we measure performance, robustness and size" });
  const metrics = [
    { name: "Suboptimality", html: R`\(S = \dfrac{J_T(K;c) - J_T(K^{*};c)}{J_T(K^{*};c)}\)` },
    { name: "Policy size", html: R`\(\lvert K \rvert = \min\big\{ d_{\mathrm{out}}\, d_{\mathrm{in}},\ r\,(d_{\mathrm{out}} + d_{\mathrm{in}} + 1) \big\}\)` },
    { name: "Relative degradation", html: R`\(\kappa = \dfrac{\hat J_T(K; c)}{\hat J_T(K; \varnothing)}\)` },
    { name: "Absolute degradation", html: R`\(\dfrac{\Delta \hat J}{\hat J^{*}} = \dfrac{\hat J_T(K; c) - \hat J_T(K; \varnothing)}{\hat J_T(K^{*}; \varnothing)}\)` },
  ];
  for (let n = 1; n <= metrics.length; n++) beat({ actors: { list: { id: "metrics", kind: "defs", items: metrics, shown: n } } });

  // ================================================================================== PART I ====
  start("I", "The solvers", "solvers", { chip: "Ch. 3", headline: "Getting to know the solvers" });
  beat({ actors: { loop: { inflated: true, size: "large" } } });
  for (let cols = 1; cols <= 3; cols++) beat({ transition: cols === 1 ? "zoom" : undefined, actors: { portal: {}, grid: { cols } } });
  beat({ actors: { portal: {}, grid: { cols: 3, dim: [0] } } });

  {
    const d = D.lqr_identified, m = meta(d), n = D.lqr_noise, mn = meta(n);
    const keys = ["ce_dare", "mb_est", "spi_est", "mf_npg", "spi_mf"];
    const CLOSE = "Without a model, identification gets close to the optimum";
    start("I", "Without the model", "withoutModel", { annotation: "<i>large</i> inflation" });
    beat({ chip: "Fig. 3.4", headline: "<i>IdS</i> reduces the gain rank to 1",
      annotation: "<i>large</i> inflation, mean over ten seeds",
      actors: { plot: { slots: 5, y: { kind: "log", domain: [100, 1e5], label: `Policy size |${it("K")}|` },
        marks: keys.map((k, i) => ({ id: k, slot: i, color: m[k].color, label: m[k].label,
          value: d.table[`${k}|large`].policy_complexity, text: int(d.table[`${k}|large`].policy_complexity) })) } } });
    const all = boxes(m, keys, (k) => d.subopt[`${k}|large`]);
    const y = { ...fit("symlog", all.flatMap((c) => span(c.cell))), label: SUB };
    beat({ chip: "Fig. 3.5", headline: CLOSE, actors: { plot: { slots: 5, y, marks: all.slice(0, 3) } } });
    beat({ chip: "Fig. 3.5", headline: `${CLOSE}; the <span class='nw'>model-free</span> solvers do worse`, actors: { plot: { slots: 5, y, marks: all } } });

    start("I", "Measurement noise", "measurement", { chip: "Fig. 3.8" });
    const meas = boxes(mn, ["baseline", "mb_est", "spi_est"], (k) => n.cells["measurement|divergent"].abs[k]);
    beat({ headline: "Under measurement noise, the <span class='nw'>rank-1</span> <i>IdS</i> degrades slightly less than the <span class='nw'>full-rank</span> <i>IdP</i>",
      annotation: `Measurement noise ${AT}; the same holds for <i>TrS</i> and <i>TrP</i>`,
      actors: { plot: { frame: { x0: 480, x1: 1440 }, slots: 3, y: { ...tight(meas.flatMap((c) => span(c.cell))), label: ABS }, marks: meas } } });
    // The hypothesis alone on the stage; it sinks away again when the next scene follows.
    beat({ chip: "", actors: { callout: HYPOTHESIS } });

    const ROBUST = "<i>MfS</i> seems to be robust against control noise";
    start("I", "A barely acting controller", "mfs", { chip: "Fig. 3.7" });
    const noise = boxes(mn, ["baseline", ...keys], (k) => n.cells["control|divergent"].rel[k]);
    const kappaY = { ...fit("log", [1, 10, ...noise.flatMap((c) => span(c.cell))]), label: KAPPA };
    beat({ headline: ROBUST, annotation: `Under control noise ${AT}`, actors: { plot: { slots: 6, y: kappaY, marks: noise } } });
    // The stored clean-loop episode: the mass follows the stored position, the plot shows the control input.
    const tr = d.trajectories;
    const run = (k) => ({ id: k, label: m[k].label, color: m[k].color, pos: tr.runs[k].p, trace: tr.runs[k].u, dt: tr.dt });
    const acting = (ks) => ({ sim: { id: `acting-${ks.join("-")}`, runs: ks.map(run), seconds: 8, reach: 5, play: 4,
      y: { domain: [-1, 3], ticks: [-1, 0, 1, 2, 3], label: `Control input ${it("u")}` } } });
    const CLEAN = `Clean loop, <i>large</i> inflation, seed ${tr.seed}`;
    beat({ chip: "Fig. 3.9", headline: ROBUST, annotation: CLEAN, actors: acting(["spi_mf"]) });
    beat({ chip: "Fig. 3.9", headline: "But is instead just a barely acting controller", headlineDelay: 5, annotation: CLEAN, actors: acting(["spi_mf", "ce_dare"]) });

    // The chart of all solvers on the left, the control-noise model on the right.
    start("I", "Multiplicative control noise", "multNoise", { chip: "Fig. 3.7",
      headline: "The effect of multiplicative noise" });
    beat({ annotation: `Under control noise ${AT}`, actors: {
      plot: { frame: { x0: 317, x1: 1150 }, slots: 6, y: kappaY, marks: noise },
      aside: { id: "mult", x: 1270, y: 600, w: 560, html: R`\(\begin{aligned} \tilde{v}_k &= (\mathbf{1}_{d_{\mathrm{out}}} + n^{\mathrm{c}}_k) \odot v_k \\[8pt] n^{\mathrm{c}}_k &\sim \mathcal{N}(0, \sigma_{\mathrm{c}}^2 I_{d_{\mathrm{out}}}) \end{aligned}\)` } } });

    start("I", "The hypothesis again", "hypothesisAgain");
    beat({ actors: { callout: HYPOTHESIS } });

    start("I", "The frozen part of the initial gain", "frozen", { chip: "App. B",
      annotation: R`The range of \(U_1\) spans 2 of the \(d_{\mathrm{in}} = 200\) observed directions` });
    beat({ transition: "morph", headline: R`We start from a <span class='nw'>full-rank</span> gain whose part \(K_\perp\) the plant never sees`, actors: { range: { step: 1 } } });
    beat({ headline: R`On the clean loop, every observation lies in the range of the lift, so <span class='nw'>full-rank</span> PG never changes \(K_\perp\)`, actors: { range: { step: 2 } } });
    beat({ headline: R`Measurement noise leaves this range, and \(K_\perp\) turns it into control in every step`, actors: { range: { step: 3 } } });
    const rows = n.frozen_gain, color = { Baseline: INK, TrP: "#0072B2", TrS: "#009E73", IdD: "#D55E00", IdP: "#0072B2", IdS: "#009E73" };
    beat({ chip: "Tab. B.1", headline: "The effect, shown by our data",
      annotation: R`\(\lVert \tilde K P_\perp \rVert_F\) after training, <i>large</i> inflation, mean over ten seeds`,
      actors: { plot: { slots: 6, y: { kind: "linear", domain: [0, 0.6], ticks: [0, 0.25, 0.5], label: "Size of the part outside the range" },
        marks: rows.map((r) => ({ id: r.solver, color: color[r.solver], value: r.perp, label: r.solver, text: r.perp.toFixed(3) })) } } });
  }

  const finding = (no, html, extra = {}) => ({ no, html, ...extra });
  const findings = (id, items, steps, swapFrom = Infinity) => steps.forEach((shown, i) => beat({ actors: { list: {
    id, kind: "findings", shown, items: items.map((it) => ({ ...it, swapped: !!it.alt && i >= swapFrom })) } } }));

  start("I", "Findings I", "findings1", { headline: "What we found with the LQR solvers" });
  findings("f1", [
    finding("I.1", "With and without the true model, S-PI reduces the gain to rank 1 <span class='nw'>(<i>TrS</i>, <i>IdS</i>).</span>"),
    finding("I.2", "Without a model, the identification-based solvers come close to the optimum; the <span class='nw'>model-free</span> ones need more iterations and perform worse."),
    finding("I.3", "Low-dimensional controllers are less affected by measurement noise.",
      { alt: R`The gap under measurement noise comes from the part of \(\tilde K_0\) outside the range of \(U_1\), which <span class='nw'>full-rank</span> PG cannot remove.` }),
    finding("I.4", "Low degradation under control noise can mean a barely acting controller <span class='nw'>(<i>MfS</i>).</span>"),
  ], [1, 2, 3, 3, 4], 3);

  // ================================================================================== PART II ===
  start("II", "PPO", "ppo", { chip: "Sec. 4.1", headline: "We replace the controller by an actor trained by PPO" });
  beat({ actors: { loop: { inflated: true, size: "large", policy: true } } });

  start("II", "Architectures", "arch", { chip: "Fig. A.1", headline: "The difference in the architecture of our actors",
    annotation: `<span class="swatch is-trained"></span>trained by PPO<span class="legend-gap"></span>` +
      `<span class="swatch is-frozen"></span>fitted before PPO, then frozen<span class="legend-gap"></span>` +
      `<span class="swatch is-fixed"></span>fixed random projection` });
  // All architectures at once.
  beat({ transition: "zoom", actors: { portal: {}, arch: { rows: ROWS.length, focus: null },
    tags: Object.fromEntries(ROWS.map((r, k) => [r.key, { x: 96, y: rowY(k), ax: 0, alpha: 1 }])) } });

  start("II", "Parameters", "params", { chip: "Tab. 4.2" });
  ["<i>large</i> inflation", "The hatched share is fitted before PPO and frozen", "<i>large</i> inflation"].forEach((annotation, step) => beat({
    annotation, transition: step === 0 ? "morph" : undefined,
    headline: step < 2 ? "The difference in the parameters of our actors" : "<i>StE</i> needs more than 90&thinsp;% fewer actor parameters than <i>FcE</i> and <i>OrB</i>",
    actors: { params: { step }, tags: Object.fromEntries(ORDER.map((k) => [k, { x: barX(k, step), y: TAG_Y, ax: -50, alpha: shownAt(k, step) ? 1 : 0 }])) } }));

  {
    const d = D.rl_sizes, m = meta(d), n = D.rl_noise, mn = meta(n);
    start("II", "Results without noise", "results", { chip: "Fig. 4.2",
      headline: "<i>OrB</i> and <i>FcE</i> reach the lowest suboptimality; <i>StE</i> follows with a fraction of their parameters" });
    const y = { ...fit("symlog", ORDER.flatMap((k) => span(d.subopt[`${k}|large`]))), label: SUB };
    beat({ transition: "morph", annotation: "<i>large</i> inflation; all test episodes of ten seeds",
      actors: { plot: { slots: 6, y, marks: boxes(m, ORDER, (k) => d.subopt[`${k}|large`], { labels: false }) }, tags: tagsAt(ORDER) } });

    const keys = ["baseline", ...ORDER];
    const noise = (ch, metric) => {
      const marks = boxes(mn, keys, (k) => n.cells[`${ch}|divergent`][metric][k], { labels: false });
      const values = marks.flatMap((c) => span(c.cell));
      const y = metric === "rel" ? { ...fit("log", [1, 10, ...values]), label: KAPPA } : { ...fit("symlog", values), label: ABS };
      return { plot: { slots: 7, y, marks }, tags: tagsAt(keys.filter((k) => marks.some((c) => c.id === k))) };
    };
    start("II", "Control noise", "controlNoise", { chip: "Fig. 4.5", headline: "Under control noise, more trainable parameters keep the controller slightly more robust" });
    beat({ transition: "morph", annotation: `Control noise ${AT}`, actors: noise("control", "rel") });
    beat({ annotation: `Control noise ${AT}`, actors: noise("control", "abs") });
    start("II", "Measurement noise", "measurementRL", { chip: "Fig. 4.6", headline: "Under measurement noise, <i>StE</i> degrades as little as <i>FcE</i>, with far fewer parameters" });
    beat({ transition: "morph", annotation: `Measurement noise ${AT}`, actors: noise("measurement", "abs") });
  }

  start("II", "Findings II", "findings2", { headline: "What we found with reinforcement learning" });
  findings("f2", [
    finding("II.1", "A low-dimensional latent state neither improves nor hurts performance <span class='nw'>(<i>OrB</i> ≈ <i>FcE</i>).</span>"),
    finding("II.2", "<i>StE</i> performs similarly to <i>FcE</i> and <i>OrB</i> with more than 90&thinsp;% fewer parameters."),
    finding("II.3", "Under control noise, more trainable parameters tend to keep the controller slightly more robust."),
    finding("I.3", "<i>StE</i> seems to degrade less under measurement noise, but the spread across seeds is large."),
  ], [1, 2, 3, 4]);

  // ================================================================================== PART III ==
  {
    const d = D.pixel_solvers, m = meta(d), keys = ["ppo_fc_extractor", "ppo_bottleneck", "ppo_encoder_scalable", "ppo_mlp"];
    start("III", "Pixel inflation", "pixel", { chip: "Fig. 5.3" });
    const y = { ...fit("symlog", keys.flatMap((k) => [...span(d.large[k]), ...span(d.pixel[k])])), label: SUB };
    beat({ headline: "Under <i>large</i>, <i>FcE</i> and <i>OrB</i> are on par …",
      annotation: R`<i>large</i> inflation, \(200 \times 100\)`,
      actors: { plot: { frame: { x0: 420, x1: 1500 }, slots: 4, y, marks: boxes(m, keys, (k) => d.large[k]) } } });
    // The boxes of large stay behind as faint ghosts, so the change to pixel can be read off.
    const ghosts = keys.filter((k) => d.large[k]?.box).map((k) => ({ id: `${k}-large`, slot: keys.indexOf(k), color: m[k].color, cell: d.large[k], ghost: true }));
    beat({ headline: "… at <i>pixel</i> size, the projection of <i>OrB</i> hurts",
      annotation: R`<i>pixel</i> inflation, \(18{,}432 \times 256\); faint: <i>large</i>`,
      actors: { plot: { frame: { x0: 420, x1: 1500 }, slots: 4, y, marks: [...boxes(m, keys, (k) => d.pixel[k]), ...ghosts] } } });
  }

  start("III", "The camera environment", "camera", { chip: "Fig. 5.4", headline: "The agent sees two 96 × 96 frames of a mass that 256 thrusters move along a rail" });
  beat({ pdf: true, annotation: "0.25 m per pixel; each action is held for 0.3 s", actors: { loop: { inflated: true, size: "pixel", policy: true, camera: true } } });
  beat({ annotation: "0.25 m per pixel; each action is held for 0.3 s", actors: { setup: {} } });

  start("III", "The PVE architecture", "pve", { chip: "Sec. 5.2.2",
    headline: "<i>PVE</i> encodes a position from each frame, and the velocity from their difference",
    annotation: `<span class="swatch is-trained"></span>trained by PPO<span class="legend-gap"></span>` +
      `<span class="swatch is-frozen"></span>pretrained with robotic priors, then frozen` });
  beat({ actors: { pve: {} } });

  {
    const d = D.perception, m = meta(d), keys = ["ppo_pixel_fc", "ppo_pixel_ortho", "ppo_pixel_estimator", "ppo_pixel_posvel"];
    const frame = { x0: 420, x1: 1500 };
    start("III", "Results in the camera environment", "resultsCamera", { chip: "Fig. 5.6" });
    const marks = boxes(m, keys, (k) => d.subopt[k]);
    beat({ headline: "<i>FcE</i> stays unbeaten", annotation: "Against the Oracle; all test episodes of ten seeds",
      actors: { plot: { frame, slots: 4, y: { ...fit("symlog", marks.flatMap((c) => span(c.cell))), label: SUB }, marks } } });

    start("III", "PVE on the clean loop", "pveReplay", { chip: "Fig. B.2", headline: "On the clean loop, <i>PVE</i> barely controls the mass",
      annotation: "<i>PVE</i> on the clean loop, replay of seed 836 at four times the speed" });
    beat({ actors: { replay: { id: "pve-clean", file: "ppo_pixel_posvel__clean-none.json" } } });

    // Boxes over the ten seeds: a mean ± std whisker would reach above 1, which R² cannot.
    // The same four boxes glide from position to velocity to control; the control boxes then glide into the overview.
    const R2Y = { kind: "linear", domain: [-0.2, 1.1], ticks: [0, 0.25, 0.5, 0.75, 1] };
    const single = (key, what) => ({ plot: { frame, slots: 4, y: { ...R2Y, label: R2(what) },
      marks: keys.map((k) => ({ id: `${k}|single`, color: m[k].color, label: m[k].label, cell: d[key][k], text: `mean ${d[key][k].mean.toFixed(2)}` })) } });
    start("III", "What the latent states encode", "probe", { chip: "Tab. 5.4",
      annotation: "Linear probe from the latent state, over ten seeds" });
    beat({ headline: "All encoders except <i>OrB</i> encode the position in their latent state", actors: single("r2_position", "true position") });
    beat({ headline: "<i>PVE</i> encodes velocity, <i>ScE</i> does not", actors: single("r2_velocity", "true velocity") });
    beat({ headline: "<i>PVE</i> encodes the optimal control almost perfectly, <i>FcE</i> the least", actors: single("r2_control", "optimal control") });

    // Grouped by controller: position, velocity and control side by side.
    // Position, velocity and control (the acceleration of the double integrator) as p, ṗ, p̈.
    const dots = (mark) => `p<tspan dx="-14" dy="-4">${mark}</tspan>`;
    const QUANT = [["r2_position", "p"], ["r2_velocity", dots("˙")], ["r2_control", dots("¨")]];
    start("III", "Encoding overview", "probeAll", { chip: "Tab. 5.4",
      headline: "<i>FcE</i> and <i>PVE</i> encode all, yet <i>PVE</i> performs far worse",
      annotation: R`Linear probe from the latent state to position \(p\), velocity \(\dot p\) and optimal control \(\ddot p\); means over ten seeds` });
    beat({ actors: { plot: { frame: { y1: 840 }, slots: 15, y: { ...R2Y, label: `${it("R")}<tspan dy="-10" font-size="17">2</tspan>` },
      groups: keys.map((k, g) => ({ from: g * 4, to: g * 4 + 2, label: `<tspan font-style="normal" font-weight="600">${m[k].label}</tspan>` })),
      marks: keys.flatMap((k, g) => QUANT.map(([key, name], j) => ({ id: key === "r2_control" ? `${k}|single` : `${k}|${key}`,
        slot: g * 4 + j, color: m[k].color, labelHTML: name, italic: true, cell: d[key][k], text: d[key][k].mean.toFixed(2) }))) } } });

    const n = D.perception_noise, mn = meta(n);
    start("III", "Noise and screen exits", "exits", { chip: "Fig. 5.9, 5.10", headline: "Under noise, many episodes end with a screen exit" });
    const x = { kind: "cat", categories: LEVELS };
    const pair = (ch) => {
      const abs = keys.map((k) => ({ id: k, color: mn[k].color, label: mn[k].label,
        y: LEVELS.map((lv) => (lv === "none" ? 0 : n.cells[`${ch}|${lv}`].abs[k]?.mean ?? null)) }));
      const term = keys.map((k) => ({ id: k, color: mn[k].color, label: mn[k].label,
        y: LEVELS.map((lv) => { const c = n.cells[lv === "none" ? "clean|none" : `${ch}|${lv}`].term[k]; return c && c.mean !== null ? 100 * c.mean : null; }) }));
      return {
        plot: { frame: { x0: 220, x1: 900, y0: 350, y1: 860 }, title: "Absolute degradation, mean", x, lines: abs,
          y: { kind: "symlog", linthresh: 1, domain: [0, 100], ticks: [0, 10, 100] } },
        plot2: { frame: { x0: 1120, x1: 1800, y0: 350, y1: 860 }, title: "Episodes that end with a screen exit", x, lines: term,
          y: { kind: "linear", domain: [0, 100], ticks: [0, 25, 50, 75, 100], fmt: (v) => `${v} %` } },
      };
    };
    beat({ annotation: "Measurement noise, over the intensities", actors: pair("measurement") });
    beat({ annotation: "Parametric uncertainty, over the intensities", actors: pair("parametric") });
  }

  // FcE in one episode: clean, then under measurement noise, always with what the agent sees.
  start("III", "FcE under measurement noise", "fcReplay", { chip: "seed 836" });
  const fc = (cell) => `ppo_pixel_fc__${cell}.json`;
  // Earlier runs stay as faint lines in their own colours, so the three can be compared.
  const fcRuns = [
    { file: fc("clean-none"), color: TUHH_INK, label: "clean loop" },
    { file: fc("measurement-standard"), color: DEEP, label: "standard", noisy: true },
    { file: fc("measurement-divergent"), color: BUOY, label: "divergent", noisy: true },
  ];
  const fcBeat = (i, headline, annotation) => beat({ headline, annotation, actors: { replay: {
    id: `fc-${i}`, ...fcRuns[i], ghosts: fcRuns.slice(0, i).map(({ file, color, label }) => ({ file, color, label })) } } });
  fcBeat(0, "On the clean loop, <i>FcE</i> brings the mass to rest", "<i>FcE</i> on the clean loop, replay at four times the speed");
  fcBeat(1, "Under measurement noise at <i>standard</i>, it holds the mass slightly off the origin",
    "<i>FcE</i> under measurement noise at <i>standard</i>, replay at four times the speed");
  fcBeat(2, "At <i>divergent</i>, it can no longer hold the mass near the origin",
    "<i>FcE</i> under measurement noise at <i>divergent</i>, replay at four times the speed");

  start("III", "Findings III", "findings3", { headline: "What we found with perception" });
  findings("f3", [
    finding("III.1", "<i>FcE</i> is unbeaten on the clean loop; the bottleneck of <i>OrB</i> does not help."),
    finding("III.2", R`Encoding all relevant states matters: <i>PVE</i> encodes velocity <span class='nw'>(\(R^2 \approx 0.68\)),</span> <i>ScE</i> does not.`),
    finding("III.3", "Under noise, many episodes end with a screen exit, so the costs hit a ceiling. A flattening curve is no sign of robustness."),
    finding("I.3", "For measurement noise, no advantage of low-dimensional latent states was observed."),
  ], [1, 2, 3, 4]);

  // ============================================================================== CONCLUSIONS ===
  const columns = (id, left, right, steps) => steps.forEach((shown) => beat({ actors: { list: { id, kind: "columns", shown,
    items: [...left.map((html, i) => ({ html, col: 1, head: i === 0 })), ...right.map((html, i) => ({ html, col: 2, head: i === 0 }))] } } }));
  start("C", "What we can and cannot say", "conclusions", {
    headline: "Low-dimensional structures tend to cost performance, except for specific architectures, and do not add robustness" });
  columns("say", [
    "What we can say",
    "For LQR, a low-rank gain reaches the performance of the full-rank one with far fewer parameters <span class='nw'>(<i>TrS</i>, <i>IdS</i>).</span>",
    "A pretrained latent projector with the right architecture performs similarly to fully connected networks, with more than 90&thinsp;% fewer parameters <span class='nw'>(<i>StE</i>).</span>",
    "A bottleneck inside the network does not help <span class='nw'>(<i>OrB</i> against <i>FcE</i>).</span>",
    "Low degradation under control noise can also hint at a barely acting controller.",
  ], [
    "What we cannot say",
    "That low-dimensional latent states improve robustness to measurement noise: we found no evidence.",
    "That the RL differences are significant.",
    "Much about robustness in the camera environment: too many episodes end with a screen exit.",
  ], [5, 9]);

  start("C", "Outlook", "outlook", { headline: "What we would do differently, and what remains to be tested" });
  columns("outlook", [
    "Done differently now",
    "Calibrate the learning rates at <i>pixel</i> size instead of extrapolating them.",
    "Improve the camera: anti-aliasing and more stacked frames, so that velocity becomes visible.",
    "Distribute the parameters better between extractor and actor.",
  ], [
    "Future experiments",
    "Better imaging for better position and velocity encodings.",
    "More complex systems, e.g. a walking humanoid robot.",
    "Transfer to a real setup.",
  ], [4, 8]);

  start("C", "Closing", "closing", { route: false });
  beat({ actors: { title: { closing: true } } });

  // =================================================================================== BACKUP ===
  // After the closing scene, an overview with one panel per topic. A panel opens its topic, the
  // arrows step through it, and at its end the next click leads back to the overview (stage.js).
  const topics = [];
  start("X", "Overview", "overview",
    { route: false, hub: true, headline: "Further details" });
  beat({ actors: { overview: { topics } } });
  /** Open a backup topic: its panel on the overview; the scenes started after it belong to it. */
  const topic = (id, title, text, ref) => { openTopic = id; topics.push({ id, title, text, ref, first: beats.length }); };

  const table = (head, rows) => `<table><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr>${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</table>`;
  /** A backup derivation: one equation per click, smaller than in the talk. */
  const steps = (id, items, more = {}) => items.forEach((_, i) => beat({ actors: { list: { ...eq(id, items, i + 1), dense: true, ...more } } }));

  topic("truemodel", "With the true model", "<i>TrP</i> and <i>TrS</i>: convergence, rank 1 at every size, and noise", "Sec. 3.1");
  {
    const d = D.lqr_true, m = meta(d);
    const SLOW = "<i>TrP</i> stops after 450 iterations";
    start("X", "Convergence with the true model", "convergence", { chip: "Fig. B.1", headline: SLOW,
      annotation: "<i>large</i> inflation; median and min–max over ten seeds" });
    const line = (k, draw) => ({ id: k, color: m[k].color, label: m[k].label, x: d.curves[k].x, y: d.curves[k].median, lo: d.curves[k].low, hi: d.curves[k].high, wait: 0.9, draw });
    const base = { y: { kind: "log", domain: [1e-6, 10], label: "Training suboptimality" }, x: { kind: "linear", domain: [0, 450], ticks: [0, 100, 200, 300, 400] } };
    // Each curve is drawn slowly and named at its end; the comparison is only stated once TrS is complete.
    beat({ actors: { plot: { ...base, lines: [line("mb_pg", 5)] } } });
    beat({ headline: `${SLOW}, making it slower and worse than <i>TrS</i>`, headlineDelay: 4.2,
      actors: { plot: { ...base, lines: [line("mb_pg", 5), { ...line("spi", 3), wait: 0.5 }] } } });

    start("X", "Rank 1 at every size", "rank1", { chip: "Tab. 3.1" });
    const sizes = ["small", "medium", "large"], keys = ["mb_pg", "spi"];
    const frame = { y1: 840 };
    const groups = sizes.map((s, g) => ({ from: g * 3, to: g * 3 + 1, label: s }));
    const each = (f) => sizes.flatMap((s, g) => keys.map((k, j) => ({ id: `${k}|${s}`, slot: g * 3 + j, color: m[k].color, label: m[k].label, ...f(k, s) })));
    beat({ headline: "<i>TrS</i> reduces the gain to rank 1 at every inflation size …", annotation: "Mean over ten seeds",
      actors: { plot: { frame, slots: 8, groups, y: { kind: "log", domain: [1, 1e5], label: `Policy size |${it("K")}|` },
        marks: each((k, s) => ({ value: d.table[`${k}|${s}`].policy_complexity, text: int(d.table[`${k}|${s}`].policy_complexity) })) } } });
    const cells = each((k, s) => ({ cell: d.subopt[`${k}|${s}`] }));
    beat({ chip: "Fig. 3.1", headline: "… and also outperforms <i>TrP</i> by at least one order of magnitude in suboptimality",
      annotation: "All test episodes of ten seeds",
      actors: { plot: { frame, slots: 8, groups, y: { ...fit("log", cells.flatMap((c) => span(c.cell))), label: SUB }, marks: cells } } });
  }
  {
    const d = D.lqr_true_noise, m = meta(d), keys = ["baseline", "mb_pg", "spi"];
    start("X", "True model under noise", "trueNoise", { chip: "Fig. 3.3" });
    const state = (ch) => {
      const marks = boxes(m, keys, (k) => d.cells[`${ch}|divergent`].abs[k]);
      return { frame: { x0: 480, x1: 1440 }, slots: 3, y: { ...tight(marks.flatMap((c) => span(c.cell))), label: ABS }, marks };
    };
    beat({ headline: "Under measurement noise, the <span class='nw'>rank-1</span> <i>TrS</i> degrades slightly less than the <span class='nw'>full-rank</span> <i>TrP</i>",
      annotation: `Measurement noise ${AT}`, actors: { plot: state("measurement") } });
    beat({ transition: "morph", headline: "Under control noise it is the other way round: the <span class='nw'>full-rank</span> <i>TrP</i> degrades least",
      annotation: `Control noise ${AT}`, actors: { plot: state("control") } });
  }

  topic("lqrsetup", "LQR and setup details", R`The optimal gain \(K^{*}\), the initial states and the initial gain \(\tilde K_0\)`, "Sec. 2.1.3, 2.3.3");
  start("X", "The optimal gain", "lqrBackup", { chip: "Sec. 2.1.3", headline: "For a known linear system, LQR gives the optimal gain in closed form" });
  steps("lqr-backup", [
    { html: R`\(P = Q + A^\top P A - A^\top P B\, (R + B^\top P B)^{-1} B^\top P A\)`, reason: "The discrete algebraic Riccati equation (DARE)" },
    { html: R`\(K^{*} = (R + B^\top P B)^{-1} B^\top P A\)`, reason: "The optimal gain follows from its solution" },
    { html: R`With \(Q = I,\ R = I\): \(\quad K^{*} = [\,${D.constants.K_star[0].toFixed(3)},\ ${D.constants.K_star[1].toFixed(3)}\,]\)`,
      reason: R`On the double integrator with \(h = 0.01\,\mathrm{s}\)` },
  ]);
  start("X", "Initial states and gain", "setupBackup", { chip: "Sec. 2.3.3", headline: "Initial states, and a <span class='nw'>full-rank</span> initial gain" });
  steps("choices", [
    { html: R`\(x_0 \sim \mathcal U\big([-10, 10] \times [-1, 1]\big)\)`, reason: "Initial states: position and velocity, uniform over the box" },
    { html: R`\(\tilde K_0 = U_2^\top K_0 U_1^\top + K_\perp,\qquad U_2 K_\perp U_1 = 0\)`,
      reason: R`Initial gain: \(K_0 = [\,0.1,\ 0.5\,]\), \(\lVert K_\perp \rVert_F = 0.5\); the effective gain stays \(K_0\)` },
  ]);

  topic("proof", "Full-rank PG and the frozen part", R`Why the part of \(\tilde K_0\) outside the range of the lift stays fixed, and its cost`, "App. B.2.1");
  start("X", "Proof, the frozen part", "proofLemma",
    { chip: "App. B.2.1", headline: "Full-rank PG never updates the part of the gain outside the range of the lift" });
  steps("lemma", [
    { html: R`\(P_\perp = I_{d_{\mathrm{in}}} - U_1 U_1^\top,\quad P_\perp U_1 = 0,\quad \tilde K_j = \tilde K_j U_1 U_1^\top + \tilde K_j P_\perp\)`,
      reason: "Split every iterate into the part on the range of the lift and the part outside it" },
    { html: R`\(\tilde\Sigma_0 = \mathbb E\big[y_0 y_0^\top\big] = U_1 \Sigma_0 U_1^\top,\qquad (\tilde A - \tilde B \tilde K_j)\, U_1 = U_1 (A - B K_j)\)`,
      reason: R`On the clean loop, every observation lies in the range of \(U_1\), and the closed loop keeps it there` },
    { html: R`\(\tilde\Sigma_{\tilde K_j} = U_1 \Sigma_{K_j} U_1^\top \ \Rightarrow\ \tilde\Sigma_{\tilde K_j} P_\perp = U_1 \Sigma_{K_j} U_1^\top - U_1 \Sigma_{K_j} (U_1^\top U_1)\, U_1^\top = 0\)`,
      reason: R`\(U_1 \Sigma_{K_j} U_1^\top\) solves the inflated state-correlation equation, uniquely while \(\tilde K_j\) is stabilizing` },
    { html: R`\(\nabla f(\tilde K_j)\, P_\perp = 2\big((\tilde R + \tilde B^\top \tilde P_{\tilde K_j} \tilde B)\, \tilde K_j - \tilde B^\top \tilde P_{\tilde K_j} \tilde A\big)\, \tilde\Sigma_{\tilde K_j} P_\perp = 0\)`,
      reason: "The policy gradient has no component outside the range of the lift" },
    { html: R`\(\tilde K_{j+1} P_\perp = \tilde K_j P_\perp = \dots = \tilde K_0 P_\perp = U_2^\top K_0 U_1^\top P_\perp + K_\perp P_\perp = K_\perp P_\perp\)`,
      reason: R`So this part keeps its initial value; it vanishes only under <i>base</i>, where \(P_\perp = 0\)` },
  ]);

  start("X", "Proof, the cost under noise", "proofCost",
    { chip: "App. B.2.1", headline: "Under measurement noise, the frozen part adds a cost that only S-PI can shrink" });
  steps("noisecost", [
    { html: R`\(v_k = -\tilde K_j y_k = -\tilde K_j U_1 x_k - \tilde K_j U_1 U_1^\top n^{\mathrm m}_k - K_\perp P_\perp\, n^{\mathrm m}_k\)`,
      reason: R`With \(y_k = U_1 x_k + n^{\mathrm m}_k\), the frozen part acts on the noise outside the range of the lift` },
    { html: R`\(\mathbb E\big[v_k^\top \tilde R\, v_k\big] = \mathbb E\big[\lVert \tilde K_j U_1 x_k \rVert^2\big] + \sigma_{\mathrm m}^2 \lVert \tilde K_j U_1 U_1^\top \rVert_F^2 + \sigma_{\mathrm m}^2 \lVert K_\perp P_\perp \rVert_F^2\)`,
      reason: R`With \(\tilde R = I\); the cross terms vanish, as \(x_k\) is independent of the zero-mean, isotropic noise` },
    { html: R`\(\hat P_\perp = I - \hat C \hat C^\top \ \Rightarrow\ \tilde K_j \hat P_\perp = \tilde K_0 \hat P_\perp\)`,
      reason: R`The same holds for <i>IdP</i>, with the identified \(\hat C\) in place of \(U_1\) and \(U_2 = I\)` },
  ]);

  start("X", "Proof, S-PI shrinks the frozen part", "proofShrink",
    { chip: "App. B.2.1", headline: "S-PI acts on the whole gain, so the frozen part can only shrink" });
  steps("shrink", [
    { html: R`\(G_j = \tilde K_j - \eta \nabla f(\tilde K_j) = \Phi \operatorname{diag}(\chi_1, \dots, \chi_{\bar r})\, \Psi^\top\)`,
      reason: R`The SVD of the gradient step; \(\Phi\) and \(\Psi\) have orthonormal columns, \(\chi_i \ge 0\)` },
    { html: R`\(\tilde K_{j+1} = \Phi \operatorname{diag}(s_1, \dots, s_{\bar r})\, \Psi^\top = \sum_{i=1}^{\bar r} s_i\, (\Phi e_i)(\Psi e_i)^\top\)`,
      reason: R`The proximal step soft-thresholds the singular values, \(s_i = \max\{\chi_i - \eta\lambda, 0\}\); a sum of rank-1 terms` },
    { html: R`\(\tilde K_{j+1} P_\perp = \sum_{i=1}^{\bar r} s_i\, (\Phi e_i)(P_\perp \Psi e_i)^\top\)`,
      reason: R`\(P_\perp\) is symmetric, so it moves onto the right singular vectors` },
    { html: R`\(\lVert \tilde K_{j+1} P_\perp \rVert_F^2 = \sum_{i,l} s_i s_l\, (\Phi e_i)^\top (\Phi e_l)\, (P_\perp \Psi e_l)^\top (P_\perp \Psi e_i) = \sum_{i=1}^{\bar r} s_i^2\, \lVert P_\perp \Psi e_i \rVert^2\)`,
      reason: R`\(\lVert M \rVert_F^2 = \operatorname{tr}(M^\top M)\); the columns of \(\Phi\) are orthonormal, so only \(i = l\) remains` },
    { html: R`\(\le \sum_{i=1}^{\bar r} \chi_i^2\, \lVert P_\perp \Psi e_i \rVert^2 = \lVert G_j P_\perp \rVert_F^2\)`,
      reason: R`\(0 \le s_i \le \chi_i\); the same identity for \(G_j\), without the thresholding` },
    { html: R`\(= \lVert \tilde K_j P_\perp - \eta \nabla f(\tilde K_j) P_\perp \rVert_F^2 = \lVert \tilde K_j P_\perp \rVert_F^2\)`,
      reason: R`On the clean training loop, the gradient has no part outside the range of the lift (lemma); <i>IdS</i>: \(\hat P_\perp\)` },
  ], { compact: true });
  topic("sigma", "Calibrated noise levels", R`The \(\sigma\) of each noise channel at each intensity`, "Tab. A.2");
  start("X", "Calibrated noise levels", "sigma", { chip: "Tab. A.2",
    headline: R`The calibrated \(\sigma\) of each noise channel` });
  const sg = D.constants.sigma;
  beat({ actors: { list: eq("sigma", [{ html: table(["Channel", ...LEVELS.slice(1).map((l) => `<i>${l}</i>`)],
    [[R`\(\kappa_\ell\)`, ...LEVELS.slice(1).map((l) => D.constants.kappa_targets[l])],
      ...["measurement", "control", "parametric", "disturbance"].map((ch) => [ch, ...LEVELS.slice(1).map((l) => sg[ch][l])])]) }]) } });

  topic("ppo", "PPO", "Where it is used, actor and critic, and the clipped objective", "Sec. 4.1.1");
  {
    start("X", "Where PPO is used", "ppoUse", { chip: "Sec. 4.1.1",
      headline: "PPO is one of the most used RL algorithms in robotics" });
    const card = (x, title, html, cap) => ({ id: title, x, y: 560, w: 500, h: 260, cap,
      html: `<b>${title}</b><span class="sub">${html}</span>` });
    beat({ annotation: "Proximal Policy Optimization, Schulman et al. (2017)", actors: { flow: { id: "ppo-use", nodes: [
      card(380, "Legged robots", "ANYmal learns to walk in minutes in simulation, then on the real robot", "Rudin et al. (2022)"),
      card(960, "Dexterous hands", "A robot hand learns to turn a cube in its fingers, trained only in simulation", "OpenAI, Andrychowicz et al. (2020)"),
      card(1540, "Drone racing", "Swift beats human world champions in first-person-view drone racing", "Kaufmann et al. (2023)"),
    ] } } });

    start("X", "Actor and critic", "ppoAC", { chip: "Sec. 4.1.1", headline: "PPO trains an actor, guided by a critic" });
    const box = (id, x, y, w, title, html, at) => ({ id, x, y, w, h: 140, at, html: `<b>${title}</b><div>${html}</div>` });
    const nodes = [
      box("env", 960, 400, 520, "Environment", `<span class="sub">the inflated loop</span>`, 1),
      box("actor", 460, 760, 600, "Actor", R`\(\pi_\theta(v_k \mid y_k) = \mathcal N\big(\mu_\theta(y_k), \operatorname{diag}(\sigma^2)\big)\)`, 1),
      box("critic", 1460, 760, 440, "Critic", R`\(V_\phi(y_k)\)`, 2),
    ];
    const edges = [
      { d: "M700,380 H330 V683", at: 1, labels: [{ html: R`observation \(y_k\)`, x: 310, y: 540, ax: -100 }] },
      { d: "M560,690 V430 H692", at: 1, labels: [{ html: R`action \(v_k\)`, x: 580, y: 540, ax: 0 }] },
      { d: "M1220,400 H1460 V683", at: 2, labels: [{ html: R`\(y_k\), reward \(r_k\)`, x: 1480, y: 540, ax: 0 }] },
      { d: "M1240,760 H768", at: 3, labels: [{ html: R`advantage \(\hat A_k\)`, x: 1000, y: 726 },
        { html: R`\(\hat A_k \approx r_k + \gamma V_\phi(y_{k+1}) - V_\phi(y_k)\)`, x: 1000, y: 800 }] },
    ];
    [
      R`Training samples \(v_k\), with \(\sigma\) learned from \(e^{-2}\) on; the tests use the mean \(\mu_\theta(y_k)\)`,
      R`The critic learns the expected discounted return from \(y_k\) on, with \(\gamma = 0.999\)`,
      R`\(\hat A_k > 0\): better than the critic expected, so the actor makes \(v_k\) more likely`,
    ].forEach((annotation, i) => beat({ annotation, actors: { flow: { id: "ppo-ac", nodes, edges, shown: i + 1 } } }));

    start("X", "The clipped objective", "ppoClip", { chip: "Eq. (4.1)",
      headline: "PPO keeps each update close to the policy that collected the data" });
    const html = R`\(r_k(\theta) = \dfrac{\pi_\theta(v_k \mid y_k)}{\pi_{\theta_{\mathrm{old}}}(v_k \mid y_k)}, \qquad L^{\mathrm{CLIP}}(\theta) = \hat{\mathbb E}_k\Big[\min\big\{ r_k(\theta) \hat A_k,\ \operatorname{clip}\big(r_k(\theta), 1 - \varepsilon, 1 + \varepsilon\big) \hat A_k \big\}\Big]\)`;
    [
      "The same 2,048 steps are reused for up to 10 epochs of updates",
      R`On the flat part the gradient vanishes, so the update stops there; \(\varepsilon = 0.2\)`,
      "The update also stops early once the KL divergence to the old policy exceeds 0.03",
    ].forEach((annotation, i) => beat({ annotation, actors: { clip: { html, shown: i } } }));
  }

  topic("setup", "Test protocol and PPO details", "Seeds, test episodes, unstable runs, the PPO training budget and the activations", "Sec. 2.3.3, 4.1, A.5");
  start("X", "Protocol and PPO setup", "protocol", { chip: "Sec. 2.3.3, 4.1", headline: "Test protocol and PPO training setup" });
  columns("setup", [
    "Test protocol",
    R`10 seeds × 100 test episodes, \(T = 2000\) steps.`,
    "Unstable controllers and runaway policies are counted, not scored.",
    "The noise is calibrated on <i>base</i>; the control-noise ratio drops to 6.62 on <i>large</i> at <i>divergent</i>.",
  ], [
    "PPO setup",
    "Stable-Baselines3 PPO, reward = −stage cost; actor and critic 64–64 tanh by default.",
    R`\(\gamma = 0.999\), an effective horizon of 1000 steps; the final policy is evaluated.`,
    R`Budget: \(10^7\) / \(1.5 \cdot 10^7\) / \(3 \cdot 10^7\) agent steps for <i>small</i> / <i>medium</i> / <i>large</i>.`,
  ], [8]);
  start("X", "PPO details", "ppoDetails", { chip: "App. A.5", headline: "Layers and activations of the PPO actors" });
  const layers = [
    { no: "Actor", html: "64–64 with tanh, linear output: the mean action, which is evaluated deterministically.",
      reason: R`The critic has its own 64–64 tanh network with a scalar output; initial log standard deviation \(-2\)` },
    { no: "Lin", html: R`A single linear layer \(W = -K\), no hidden layers and no activation.` },
    { no: "StE", html: R`The frozen N4SID projection \(\hat C^\top\) (linear), then the 64–64 tanh actor.` },
    { no: "FcE, OrB", html: "Extractor 512–256–256 with ReLU; <i>OrB</i> then projects linearly onto 2 dimensions.",
      reason: R`The projection \(U_{\mathrm b}^\top\) is fixed and has no activation` },
    { no: "ScE", html: "Encoder 512–256 with ReLU, a linear latent state (2, or 5 in the camera environment), then a 64 ReLU head." },
    { no: "PVE", html: R`CNN with 16, 32, 64 channels (\(5 \times 5\), stride 2) and two dense layers of 128, all ReLU; linear 5-dimensional position.` },
  ];
  layers.forEach((_, i) => beat({ actors: { list: { id: "ppo-layers", kind: "findings", dense: true, items: layers, shown: i + 1 } } }));

  topic("thrusters", "The thrusters", "Effectiveness, least-norm allocation, calibration and wasted energy", "Sec. 5.2.1");
  start("X", "Thrusters", "thrusters",
    { chip: "Sec. 5.2.1", headline: "How strongly each thruster moves the mass" });
  beat({ annotation: R`Thruster \(i\) sits at the angle \(\pi i / 256\); only its push along the rail moves the mass`, actors: { setup: {} } });
  steps("thrust", [
    { html: R`\(b_i = b_{\max} \cos(\pi i / 256),\qquad u_k = b^\top v_k,\qquad (v_k)_i \in [-1, 1]\)`,
      reason: "The acceleration of the mass sums the thrusts along the rail; thruster 128 acts vertically and moves nothing" },
    { html: R`\(\displaystyle v_k = \frac{u_k\, b}{\lVert b \rVert^2}:\quad (v_k)_i = \frac{u_k \cos(\pi i / 256)}{128\, b_{\max}},\qquad \sum_{i=0}^{255} \cos^2(\pi i / 256) = 128\)`,
      reason: R`The least-norm allocation is the cheapest way to produce \(u_k\); it uses each thruster by its effectiveness` },
    { html: R`\(u_{\max} = 128\, b_{\max} = 26\ \mathrm{m/s^2} \ \ge\ 1.5 \cdot \max_{x_0} \lvert K^{*} x_0 \rvert = 1.5 \cdot 17.1\ \mathrm{m/s^2}\)`,
      reason: R`The horizontal thruster saturates first; \(K^{*}\) at the agent rate, maximum over the corners of the \(x_0\) box` },
    { html: R`\(\displaystyle \lVert v_k \rVert^2 - \frac{u_k^2}{\lVert b \rVert^2}\)`,
      reason: R`Wasted energy: charged as input cost, but sent into the null space of \(b^\top\), so it never reaches the mass` },
  ]);

  topic("extractors", "What the extractors assume", "Assumptions and fitting of <i>StE</i>, <i>ScE</i>, <i>OrB</i>, <i>FcE</i> and <i>PVE</i>", "Sec. 4.1.3, 5.2.2");
  start("X", "What the extractors assume", "extractors",
    { chip: "Sec. 4.1.3, 5.2.2", headline: "What each extractor assumes about the observation" });
  const assumptions = [
    { no: "StE", html: R`The observation is a linear lift of a linear, observable and controllable system, so \(\hat x_k = \hat C^\top y_k\) recovers the state up to a change of basis.`,
      reason: R`N4SID before PPO, then frozen; latent dimension: the identified order \(\hat n\); infeasible at <i>pixel</i> size` },
    { no: "ScE", html: "Robotic priors: the relevant state is low-dimensional, changes slowly, and actions change it proportionally and repeatably; not every observation maps to the same point.",
      reason: "Pretrained for 20 epochs on 20,000 steps, then frozen; latent dimension 2, and 5 in the camera environment" },
    { no: "OrB", html: R`A fixed random orthonormal projection \(U_{\mathrm b}^\top\) of the learned features onto \(d_{\mathrm b} = 2\) dimensions keeps what the controller needs.`,
      reason: R`Extractor 512–256–256 with ReLU, trained with PPO; the same \(U_{\mathrm b}\) for all seeds` },
    { no: "FcE", html: "No low-dimensional structure: the same extractor passes all 256 features on.",
      reason: "The control for <i>OrB</i>: separates the effect of the projection from the size of the network" },
    { no: "PVE", html: "The state is a position and its velocity: positions vary and change slowly, velocities and their magnitudes change slowly.",
      reason: R`CNN to a 5-dimensional position \(\hat p_k\), velocity \(\alpha(\hat p_k - \hat p_{k-1})\); pretrained on 20,000 agent steps, then frozen` },
  ];
  assumptions.forEach((_, i) => beat({ actors: { list: { id: "assume", kind: "findings", dense: true, items: assumptions, shown: i + 1 } } }));

  topic("n4sid", "N4SID", "How the model is identified from one trajectory, and the settings per inflation size", "Sec. 3.2.1");
  start("X", "N4SID", "n4sid", { chip: "Sec. 3.2.1" });
  beat({ headline: "N4SID identifies the model from one excited trajectory", actors: { list: { ...eq("n4sid-data", [
    { html: R`\(v_k = -\tilde K_0 y_k + \sigma_{\mathrm e} w_k,\quad w_k \sim \mathcal N(0, I_{d_{\mathrm{out}}}),\quad k = 0, \dots, T - 1\)`,
      reason: R`One trajectory under the initial gain, with an excitation of \(\sigma_{\mathrm e} = 1\) on top` }]), dense: true } } });
  {
    const node = (id, x, w, title, html, cap, at, cls = "") => ({ id, x, y: 560, w, h: 200, title, html: `<div>${html}</div>`, cap, at, cls });
    const nodes = [
      node("data", 230, 270, "Data", R`\(y_k,\ v_k\)<br>\(k < T\)`, "The measured outputs and inputs", 1),
      node("hankel", 625, 340, "Hankel matrices", R`\(\underbrace{\begin{bmatrix} V_p \\ Y_p \end{bmatrix}}_{\text{past}} \quad \underbrace{\begin{bmatrix} V_f \\ Y_f \end{bmatrix}}_{\text{future}}\)`,
        R`Windows of \(h\) steps, stacked side by side`, 1),
      node("states", 1065, 360, "Projection and SVD", R`\(Y_f \big/_{V_f} \begin{bmatrix} V_p \\ Y_p \end{bmatrix} = \Gamma_h \hat X\)`,
        R`What the past tells about the future is the state: the SVD gives its order \(\hat n\) and the sequence \(\hat X\)`, 2),
      node("ls", 1555, 520, "Least squares", R`\(\begin{bmatrix} \hat X_{k+1} \\ Y_k \end{bmatrix} \approx \begin{bmatrix} A_{\mathrm{id}} & B_{\mathrm{id}} \\ C_{\mathrm{id}} & 0 \end{bmatrix} \begin{bmatrix} \hat X_k \\ V_k \end{bmatrix}\)`,
        R`With the states known, the system matrices follow from one linear fit`, 3, "key"),
    ];
    const arrow = (x0, x1, at) => ({ d: `M${x0},560 H${x1 - 8}`, at });
    const edges = [arrow(365, 455, 1), arrow(795, 885, 2), arrow(1245, 1295, 3)];
    const flowBeat = (shown) => beat({ headline: "It estimates the states first, then fits the matrices by least squares",
      actors: { flow: { id: "n4sid", nodes, edges, shown } } });
    flowBeat(1);
    // How the windows are stacked, drawn for h = 2: the trajectory as a strip, each column of the Hankel matrix one window.
    const H = 2, cell = (id, x, y, html, at, cls = "") => ({ id, x, y, w: 110, h: 56, html: `\\(${html}\\)`, at, cls: `cell ${cls}` });
    const sx = (k) => 330 + 116 * k, cx = (j) => 560 + 120 * j, ry = [520, 586, 680, 746];
    const strip = [...Array(8).keys()].map((k) => cell(`s${k}`, sx(k), 330, `y_{${k}}`, 1))
      .concat([cell("sdots", sx(8), 330, R`\cdots`, 1, "bare"), cell("slast", sx(9), 330, "y_{T-1}", 1)]);
    const col = (j, at) => ry.map((y, r) => cell(`c${j}-${r}`, cx(j), y, `y_{${j + r}}`, at, j < 2 ? "hl" : ""));
    const lastCol = ry.map((y, r) => cell(`cl-${r}`, cx(5), y, ["y_{T-4}", "y_{T-3}", "y_{T-2}", "y_{T-1}"][r], 3));
    const window = (j) => {
      const x0 = sx(j) - 63, x1 = sx(j + 2 * H - 1) + 63, mid = (x0 + x1) / 2;
      return [{ d: `M${x0},294 H${x1} V366 H${x0} Z`, at: j + 1, until: j + 1, arrow: false, cls: "window" },
        { d: `M${mid},370 V420 H${cx(j)} V${ry[0] - 34}`, at: j + 1, until: j + 1 }];
    };
    const hankel = {
      id: "hankel",
      nodes: [...strip, ...col(0, 1), ...col(1, 2), ...col(2, 3), ...col(3, 3),
        ...ry.map((y, r) => cell(`cd-${r}`, cx(4), y, R`\cdots`, 3, "bare")), ...lastCol],
      edges: [...window(0), ...window(1),
        { d: `M${cx(0) - 70},633 H${cx(5) + 70}`, at: 3, arrow: false, cls: "divider" },
        { d: `M${cx(0) - 62},488 h-12 V778 h12`, at: 3, arrow: false },
        { d: `M${cx(5) + 62},488 h12 V778 h-12`, at: 3, arrow: false,
          labels: [{ html: R`past \(Y_p\)`, x: cx(5) + 100, y: 553, ax: 0 }, { html: R`future \(Y_f\)`, x: cx(5) + 100, y: 713, ax: 0 },
            { html: R`\(T - 2h + 1\) columns`, x: (cx(0) + cx(5)) / 2, y: 830 }] }],
    };
    [
      R`Each column holds one window of \(2h\) consecutive outputs, drawn for \(h = 2\)`,
      "The next column starts one step later",
      R`The upper \(h\) block rows are the past, the lower \(h\) the future; \(V_p\), \(V_f\) likewise from \(v_k\)`,
    ].forEach((annotation, i) => beat({ headline: "The Hankel matrices stack shifted windows of the trajectory",
      annotation, actors: { flow2: { ...hankel, shown: i + 1 } } }));
    flowBeat(2);
    flowBeat(3);
  }
  beat({ headline: "The identified matrices are unique only up to a change of basis", actors: { list: { ...eq("n4sid-basis", [
    { html: R`\(C_{\mathrm{id}} = \hat C \Theta:\quad \hat A = \Theta A_{\mathrm{id}} \Theta^{-1},\quad \hat B = \Theta B_{\mathrm{id}},\quad \hat C = C_{\mathrm{id}} \Theta^{-1}\)`,
      reason: R`The QR basis makes \(\hat C\) orthonormal, so \(\hat C^\top\) is its pseudoinverse` }]), dense: true } } });
  beat({ chip: "Tab. 3.2", headline: "The N4SID settings per inflation size", actors: { list: eq("n4sid-settings", [{
    html: table(["Inflation size", R`Trajectory length \(T\)`, R`Hankel horizon \(h\)`],
      [["<i>base</i>", "500", "5"], ["<i>small</i>", "500", "5"], ["<i>medium</i>", "500", "5"], ["<i>large</i>", "2,000", "5"]]),
    reason: R`Chosen from the sweep in App. C.4; excitation \(\sigma_{\mathrm e} = 1\), order cutoff \(10^{-3}\), maximum order 10` }]) } });

  topic("sims", "Simulations", "The optimal gain under a noise channel and intensity of your choice", "Sec. 2.3.1");
  start("X", "Simulation with a chosen noise", "simPick", { headline: R`The optimal gain \(K^{*}\) under noise, on <i>base</i> inflation` });
  // Channel and intensity are picked with the mouse; play runs the simulation (actors/sim.js).
  beat({ actors: { sim: { id: "pick", pick: { K: D.constants.K_star, levels: LEVELS.slice(1),
    channels: [["measurement", "measurement noise"], ["control", "control noise"], ["parametric", "parametric uncertainty"],
      ["disturbance", "external disturbance"]] } } } });

  topics.forEach((t) => { t.count = beats.filter((b) => b.topic === t.id).length; });

  if (/check/.test(location.search)) checkRender();
  await document.fonts.ready;
  window.deck = createStage({ root: document.querySelector("#stage"), beats, actors, math, partNames: PART_NAMES });
}

main().catch((err) => {
  console.error(err);
  document.body.insertAdjacentHTML("afterbegin",
    `<p style="position:fixed;z-index:99;padding:20px;font:20px sans-serif">Failed to load: ${err.message}.
     Serve the folder with <code>python -m http.server</code> from presentation/.</p>`);
});
