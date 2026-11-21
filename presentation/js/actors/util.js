// Small helpers shared by the actors.

const gsap = window.gsap;

export const tex = (s) => window.katex.renderToString(s, { throwOnError: false });

/** A full-stage layer holding one SVG and absolutely placed HTML labels. */
export function layer(root, cls, svg = "") {
  const el = document.createElement("div");
  el.className = `layer ${cls}`;
  el.innerHTML = `<svg viewBox="0 0 1920 1080">${svg}</svg>`;
  root.appendChild(el);
  return el;
}

/** An HTML label centred on (x, y) in stage coordinates; `ax` 0 / -50 / -100 aligns left / centre / right. */
export function label(parent, html, x, y, { cls = "", ax = -50 } = {}) {
  const el = document.createElement("div");
  el.className = `lab ${cls}`;
  el.innerHTML = html;
  parent.appendChild(el);
  gsap.set(el, { x, y, xPercent: ax, yPercent: -50 });
  return el;
}

export const ARROW = `<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8"
  orient="auto-start-reverse"><path d="M0,0.8 L10,5 L0,9.2 z" fill="#0B2A3F"/></marker>`;
