// A chart whose marks keep their identity between beats (specs.md §3.4, §5): bars, box plots
// (box = IQR, line = median, whiskers = 5th–95th percentile) and lines. Every mark is keyed by
// its id, so the same solver glides from one state to the next instead of being redrawn.
//
// State: {
//   frame: { x0, x1, y0, y1 },                      plot area in stage coordinates (optional)
//   y: { kind: "linear" | "log" | "symlog", domain, linthresh, ticks, fmt },
//   slots: n,                                       number of equal columns for the marks
//   marks: [{ id, slot, color, label, labelHTML, italic, cell | value, err, text, note, hatch, ghost }],
//   stagger: s,                                     new marks grow one after the other
//   groups: [{ from, to, label }],                  labels spanning slots
//   ref: { y, label },
//   x: { kind: "linear" | "log" | "cat", domain, categories, ticks, fmt, label },
//   lines: [{ id, color, label, x, y, lo, hi, dash, draw, wait, labelDy }],
//          draw / wait: seconds a new line takes to be drawn and waits before; its name appears at the end
// }

import { presence, tw } from "../stage.js";
import { layer } from "./util.js";

const d3 = window.d3, gsap = window.gsap;
const NS = "http://www.w3.org/2000/svg";
const FRAME = { x0: 317, x1: 1793, y0: 300, y1: 880 };
let uid = 0;

export function tickText(v, kind = "linear") {
  if (v === 0) return "0";
  const a = Math.abs(v), e = Math.round(Math.log10(a)), sign = v < 0 ? "−" : "";
  if (kind !== "linear" && Math.abs(a - 10 ** e) < 1e-9 * a && (e < 0 || e > 1)) {
    // SVG markup: the exponent as a raised, smaller tspan (set with innerHTML).
    return `${sign}10<tspan dy="-11" font-size="17">${String(e).replace("-", "−")}</tspan>`;
  }
  if (a >= 1000) return `${sign}${+(a / 1000).toPrecision(3)}k`;
  return sign + String(+a.toPrecision(3));
}

/** Axis domain that fits the values: full decades on log axes. */
export function fit(kind, values) {
  const v = values.filter((x) => Number.isFinite(x));
  const pos = v.filter((x) => x > 0);
  if (kind === "log") return { kind, domain: [10 ** Math.floor(Math.log10(d3.min(pos))), 10 ** Math.ceil(Math.log10(d3.max(pos)))] };
  if (kind === "symlog") {
    const linthresh = 10 ** Math.floor(Math.log10(d3.min(pos)));
    return { kind, linthresh, domain: [0, 10 ** Math.ceil(Math.log10(d3.max(pos)))] };
  }
  return { kind, domain: [Math.min(0, d3.min(v)), d3.max(v) * 1.1] };
}

/** All values a box-plot cell needs on the axis. */
export const span = (cell) => (cell?.box ? [cell.box.lo, cell.box.hi, cell.box.q1, cell.box.q3] : []);

function axis(ax) {
  const kind = ax.kind || "linear";
  const s = kind === "log" ? d3.scaleLog().clamp(true)
    : kind === "symlog" ? d3.scaleSymlog().constant(ax.linthresh ?? 1) : d3.scaleLinear();
  s.domain(ax.domain);
  let ticks = ax.ticks;
  if (!ticks && kind === "linear") ticks = s.ticks(5);
  if (!ticks) {
    ticks = kind === "symlog" ? [0] : [];
    const e0 = Math.ceil(Math.log10(kind === "log" ? ax.domain[0] : (ax.linthresh ?? 1) * 10) - 1e-9);
    const e1 = Math.floor(Math.log10(ax.domain[1]) + 1e-9);
    const step = Math.ceil((e1 - e0 + 1) / 6);
    for (let e = e0; e <= e1; e += step) ticks.push(10 ** e);
    if (kind === "log" && e1 - e0 <= 2) for (let e = e0; e < e1; e++) ticks.push(2 * 10 ** e, 5 * 10 ** e);
  }
  return { s, ticks, fmt: ax.fmt || ((v) => tickText(v, kind)), kind };
}

const node = (tag, attrs = {}, parent = null) => {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
};

/** Keyed join: create missing nodes, update all, fade out and remove the rest. */
function join(pool, items, key, create, update, ctx) {
  const seen = new Set();
  items.forEach((it, i) => {
    const k = key(it);
    seen.add(k);
    let n = pool.get(k);
    const fresh = !n;
    if (fresh) { n = create(it); pool.set(k, n); }
    update(n, it, fresh, i);
  });
  for (const [k, n] of pool) {
    if (seen.has(k)) continue;
    pool.delete(k);
    const root = n.el || n;
    n.clip?.remove();
    gsap.killTweensOf(root);
    if (!ctx.animate) root.remove();
    else gsap.to(root, { autoAlpha: 0, duration: 0.35, onComplete: () => root.remove() });
  }
}

export function plotActor(root) {
  const el = layer(root, "plot", `<defs></defs><g data-g="ticks"></g><g data-g="ref"></g><g data-g="lines"></g><g data-g="marks"></g><g data-g="text"></g>`);
  const G = Object.fromEntries([...el.querySelectorAll("[data-g]")].map((g) => [g.dataset.g, g]));
  const defs = el.querySelector("defs");
  const pools = { yt: new Map(), xt: new Map(), ref: new Map(), mark: new Map(), line: new Map(), group: new Map(), title: new Map() };
  const hatches = new Set();
  const hatch = (color) => {
    const id = `plot-hatch-${color.replace("#", "")}`;
    if (!hatches.has(id)) {
      hatches.add(id);
      defs.insertAdjacentHTML("beforeend", `<pattern id="${id}" width="13" height="13" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
        <rect width="13" height="13" fill="#fff"/><rect width="5" height="13" fill="${color}"/></pattern>`);
    }
    return `url(#${id})`;
  };

  function draw(state, ctx, entered) {
    const f = { ...FRAME, ...state.frame };
    const Y = axis(state.y);
    Y.s.range([f.y1, f.y0]);
    const y = (v) => Y.s(Y.kind === "log" ? Math.max(v, state.y.domain[0]) : v);
    const fade = (n, a, fresh, extra = {}) => { if (fresh) gsap.set(n, { autoAlpha: 0 }); tw(n, { autoAlpha: a }, ctx, extra); };

    // --- y ticks and gridlines ---------------------------------------------------------------
    join(pools.yt, Y.ticks, (t) => `${Y.kind}:${t}`, (t) => {
      const g = node("g", {}, G.ticks);
      return { el: g, line: node("line", {}, g), text: node("text", { "text-anchor": "end" }, g) };
    }, (n, t, fresh) => {
      // The floor of the axis is the dark line; the same tick can be a gridline in the next chart.
      n.line.setAttribute("class", t === 0 || (Y.kind === "log" && t === state.y.domain[0]) ? "base" : "grid");
      const a = { x1: f.x0 - 17, x2: f.x1 + 7, y1: y(t), y2: y(t) }, b = { x: f.x0 - 41, y: y(t) + 8 };
      n.text.innerHTML = Y.fmt(t);
      if (fresh) { gsap.set(n.line, { attr: a }); gsap.set(n.text, { attr: b }); }
      tw(n.line, { attr: a }, ctx); tw(n.text, { attr: b }, ctx);
      fade(n.el, 1, fresh);
    }, ctx);

    // --- reference line ----------------------------------------------------------------------
    join(pools.ref, state.ref ? [state.ref] : [], (r) => r.label, () => {
      const g = node("g", {}, G.ref);
      return { el: g, line: node("line", { class: "ref" }, g), text: node("text", { class: "ref-label" }, g) };
    }, (n, r, fresh) => {
      const a = { x1: f.x0, x2: f.x1, y1: y(r.y), y2: y(r.y) }, b = { x: f.x0 + 8, y: y(r.y) - 12 };
      n.text.textContent = r.label;
      if (fresh) { gsap.set(n.line, { attr: a }); gsap.set(n.text, { attr: b }); }
      tw(n.line, { attr: a }, ctx); tw(n.text, { attr: b }, ctx);
      fade(n.el, 1, fresh);
    }, ctx);

    // --- marks: bars and boxes ----------------------------------------------------------------
    const slots = state.slots || (state.marks || []).length || 1;
    const pitch = (f.x1 - f.x0) / slots;
    const bw = Math.min(150, pitch * 0.62);
    const slotX = (s) => f.x0 + (s + 0.5) * pitch;
    const base = Y.kind === "linear" ? y(Math.max(0, state.y.domain[0])) : f.y1;
    join(pools.mark, state.marks || [], (m) => m.id, (m) => {
      const g = node("g", {});
      // A ghost (the faint box of an earlier state) lies behind the marks.
      G.marks.insertBefore(g, m.ghost ? G.marks.firstChild : null);
      const n = { el: g };
      n.whisk = node("line", { class: "whisk" }, g);
      n.capLo = node("line", { class: "whisk" }, g);
      n.capHi = node("line", { class: "whisk" }, g);
      n.body = node("rect", { class: "body" }, g);
      n.med = node("line", { class: "med" }, g);
      n.label = node("text", { class: "mark-label", "text-anchor": "middle" }, g);
      n.value = node("text", { class: "mark-value", "text-anchor": "middle" }, g);
      n.note = node("text", { class: "mark-note", "text-anchor": "middle" }, g);
      return n;
    }, (n, m, fresh, i) => {
      const cx = slotX(m.slot ?? i), b = m.cell?.box;
      let top, bot, lo, hi, med;
      if (b) { top = y(b.q3); bot = Math.max(y(b.q1), top + 3); lo = y(b.lo); hi = y(b.hi); med = y(b.med); }
      else {
        const v = m.value ?? 0;
        top = Math.min(y(v), base); bot = Math.max(y(v), base);
        lo = m.err ? y(v - m.err) : (y(v) < base ? top : bot); hi = m.err ? y(v + m.err) : lo; med = top;
      }
      const isBox = !!b, hasWhisk = (isBox || !!m.err) && !m.ghost, capW = bw / 4;
      const geo = {
        whisk: { x1: cx, x2: cx, y1: lo, y2: hi },
        capLo: { x1: cx - capW, x2: cx + capW, y1: lo, y2: lo },
        capHi: { x1: cx - capW, x2: cx + capW, y1: hi, y2: hi },
        body: { x: cx - bw / 2, width: bw, y: top, height: Math.max(0, bot - top), rx: Math.min(12, bw / 5, (bot - top) / 2) },
        med: { x1: cx - bw / 2, x2: cx + bw / 2, y1: med, y2: med },
        label: { x: cx, y: f.y1 + 42 },
        value: { x: cx, y: Math.min(top, hi) - 16 },
        note: { x: cx, y: Math.min(top, hi) - (m.text ? 48 : 16) },
      };
      // A label may carry SVG markup (symbols such as ṗ and p̈, whose dots are placed as separate glyphs).
      if (m.labelHTML) n.label.innerHTML = m.labelHTML; else n.label.textContent = m.label || "";
      n.label.setAttribute("font-style", m.italic ? "italic" : "normal");
      n.value.textContent = m.text || "";
      n.note.textContent = m.note || "";
      const stroke = isBox || m.err ? m.color : "none";
      gsap.set([n.whisk, n.capLo, n.capHi], { attr: { stroke: m.err && !isBox ? "#0B2A3F" : m.color } });
      gsap.set(n.body, { attr: { fill: m.hatch ? hatch(m.color) : m.color, stroke: m.hatch ? m.color : stroke } });
      if (fresh && m.ghost) {
        for (const k of ["whisk", "capLo", "capHi", "body", "med", "label", "value", "note"]) gsap.set(n[k], { attr: geo[k] });
      } else if (fresh) {
        // New marks grow out of the baseline.
        const flat = { y1: base, y2: base };
        gsap.set(n.whisk, { attr: { ...geo.whisk, ...flat } });
        gsap.set(n.capLo, { attr: { ...geo.capLo, ...flat } }); gsap.set(n.capHi, { attr: { ...geo.capHi, ...flat } });
        gsap.set(n.med, { attr: { ...geo.med, ...flat } });
        gsap.set(n.body, { attr: { ...geo.body, y: base, height: 0 } });
        gsap.set([n.label, n.value, n.note], { attr: { x: cx } });
        gsap.set(n.label, { attr: geo.label }); gsap.set(n.value, { attr: geo.value }); gsap.set(n.note, { attr: geo.note });
        gsap.set([n.value, n.note], { autoAlpha: 0 });
      }
      const delay = fresh && entered ? 0.2 + i * (state.stagger ?? 0.04) : 0;
      for (const k of ["whisk", "capLo", "capHi", "body", "med", "label", "value", "note"]) tw(n[k], { attr: geo[k] }, ctx, { delay });
      tw([n.whisk, n.capLo, n.capHi], { autoAlpha: hasWhisk ? 1 : 0 }, ctx, { delay });
      tw(n.med, { autoAlpha: isBox ? 1 : 0 }, ctx, { delay });
      tw(n.body, { attr: { "fill-opacity": isBox ? 0.4 : 1 } }, ctx, { delay });
      tw([n.value, n.note], { autoAlpha: 1 }, ctx, { delay: delay + (fresh ? 0.45 : 0), duration: 0.4 });
      fade(n.el, m.ghost ? 0.3 : m.dim ? 0.25 : 1, fresh, { delay });
    }, ctx);

    join(pools.group, state.groups || [], (g) => g.label, () => node("text", { class: "group-label", "text-anchor": "middle" }, G.text),
      (n, g, fresh) => {
        const a = { x: (slotX(g.from) + slotX(g.to)) / 2, y: f.y1 + 84 };
        n.innerHTML = g.label;
        if (fresh) gsap.set(n, { attr: a });
        tw(n, { attr: a }, ctx); fade(n, 1, fresh);
      }, ctx);

    // The plot title, or the name of the y-axis: one horizontal line at the top of the axis.
    const title = state.title || state.y.label;
    join(pools.title, title ? [title] : [], () => "title", () => node("text", { class: "plot-title" }, G.text),
      (n, t, fresh) => {
        const a = { x: state.title ? f.x0 - 17 : f.x0 - 100, y: f.y0 - 34 };
        n.innerHTML = t;
        if (fresh) gsap.set(n, { attr: a });
        tw(n, { attr: a }, ctx); fade(n, 1, fresh);
      }, ctx);

    // --- lines ---------------------------------------------------------------------------------
    const X = state.x || { kind: "linear", domain: [0, 1], ticks: [] };
    const xs = X.kind === "cat" ? d3.scalePoint().domain(X.categories).padding(0.25)
      : X.kind === "log" ? d3.scaleLog().domain(X.domain) : d3.scaleLinear().domain(X.domain);
    xs.range([f.x0, f.x1 - (state.lines?.some((l) => l.label) ? 110 : 0)]);
    const xv = (s, i) => xs(X.kind === "cat" ? X.categories[i] : s.x[i]);
    const smooth = X.kind === "cat";   // few points per line: a smooth curve with a dot per point
    const xticks = X.kind === "cat" ? X.categories : X.ticks || (state.lines ? xs.ticks(6) : []);
    join(pools.xt, xticks, (t) => `${X.kind}:${t}`, () => node("text", { class: "xtick", "text-anchor": "middle" }, G.text),
      (n, t, fresh) => {
        const a = { x: xs(t), y: f.y1 + 40 };
        n.innerHTML = X.fmt ? X.fmt(t) : X.kind === "cat" ? t : tickText(t, X.kind);
        if (fresh) gsap.set(n, { attr: a });
        tw(n, { attr: a }, ctx); fade(n, 1, fresh);
      }, ctx);

    // End labels are pushed apart so they do not overlap.
    const ends = (state.lines || []).map((s) => {
      let k = s.y.length - 1;
      while (k > 0 && !Number.isFinite(s.y[k])) k--;
      return { id: s.id, x: xv(s, k) + 14, y: y(s.y[k]) + 8 + (s.labelDy || 0), x0: xv(s, 0), x1: xv(s, k) };
    }).sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 30);
    const endOf = Object.fromEntries(ends.map((e) => [e.id, e]));

    join(pools.line, state.lines || [], (s) => s.id, () => {
      const g = node("g", {}, G.lines), id = `plot-clip-${uid++}`;
      const clip = node("clipPath", { id }, defs), rect = node("rect", { x: 0, y: 0, width: 1920, height: 1080 }, clip);
      const inner = node("g", { "clip-path": `url(#${id})` }, g);
      return { el: g, clip, rect, band: node("path", { class: "band" }, inner), path: node("path", { class: "line" }, inner),
        dots: node("g", { class: "dots" }, inner), label: node("text", { class: "line-label" }, g), n: -1 };
    }, (n, s, fresh, i) => {
      const ok = (v) => v !== null && Number.isFinite(v) && (Y.kind !== "log" || v > 0);
      const line = d3.line().defined((_, k) => ok(s.y[k])).x((_, k) => xv(s, k)).y((_, k) => y(s.y[k]));
      const area = d3.area().defined((_, k) => ok(s.lo?.[k]) && ok(s.hi?.[k])).x((_, k) => xv(s, k))
        .y0((_, k) => y(s.lo[k])).y1((_, k) => y(s.hi[k]));
      if (smooth) { line.curve(d3.curveMonotoneX); area.curve(d3.curveMonotoneX); }
      const d = line(s.y), band = s.lo ? area(s.y) : "";
      n.label.textContent = s.label || "";
      gsap.set(n.path, { attr: { stroke: s.color, "stroke-dasharray": s.dash || null } });
      gsap.set(n.band, { attr: { fill: s.color } });
      n.label.style.fill = s.color;   // as a style: the stylesheet's text colour would win over the attribute
      const same = n.n === s.y.length && !fresh;
      if (same) { tw(n.path, { attr: { d } }, ctx); tw(n.band, { attr: { d: band } }, ctx); }
      else { gsap.set(n.path, { attr: { d } }); gsap.set(n.band, { attr: { d: band } }); }
      if (smooth) {
        while (n.dots.children.length < s.y.length) node("circle", { r: 8, fill: s.color }, n.dots);
        [...n.dots.children].forEach((c, k) => {
          const at = { cx: xv(s, Math.min(k, s.y.length - 1)), cy: ok(s.y[k]) ? y(s.y[k]) : f.y1 };
          if (!same) gsap.set(c, { attr: at });
          tw(c, { attr: at, autoAlpha: ok(s.y[k]) ? 1 : 0 }, ctx);
        });
      }
      n.n = s.y.length;
      const e = endOf[s.id], at = { x: e.x, y: e.y };
      if (fresh) gsap.set(n.label, { attr: at });
      tw(n.label, { attr: at }, ctx);
      gsap.killTweensOf(n.rect);
      gsap.set(n.rect, { attr: { x: 0, width: 1920 } });
      if (fresh && ctx.animate && ctx.dir > 0) {
        // A new line is drawn from left to right; its name appears once it is complete.
        const wait = s.wait ?? 0.25 + i * 0.1, draw = s.draw ?? 1.4;
        gsap.fromTo(n.rect, { attr: { x: 0, width: e.x0 - 6 } }, { attr: { width: e.x1 + 14 }, duration: draw, delay: wait,
          ease: draw > 2 ? "none" : "power1.inOut", onComplete: () => gsap.set(n.rect, { attr: { width: 1920 } }) });
        gsap.fromTo(n.label, { autoAlpha: 0 }, { autoAlpha: 1, duration: 0.5, delay: wait + draw - 0.1 });
        gsap.set(n.el, { autoAlpha: s.dim ? 0.25 : 1 });
      } else {
        gsap.set(n.label, { autoAlpha: 1 });
        fade(n.el, s.dim ? 0.25 : 1, fresh);
      }
    }, ctx);
  }

  /** Forget all marks: a chart that arrives by travel or zoom starts empty instead of rearranging the last one. */
  function reset() {
    for (const pool of Object.values(pools)) {
      for (const n of pool.values()) { const r = n.el || n; gsap.killTweensOf(r); n.clip?.remove(); r.remove(); }
      pool.clear();
    }
  }

  return {
    to(state, ctx) {
      const entered = presence(el, !!state, ctx) && !!state;
      if (entered && ctx.transition !== "morph") reset();
      if (state) draw(state, ctx, entered);
    },
  };
}
