// Stage engine (specs.md §5): one persistent 1920 × 1080 stage. Actors live on it; a beat declares
// the state of every visible actor, and moving between beats tweens from one declaration to the next.

const gsap = window.gsap;

export const DUR = 0.8;
export const EASE = "power3.inOut";
const TRAVEL = 200;

// The last tween per target and set of properties. A tween that is still waiting for its delay is
// not stopped by GSAP's automatic overwrite, so on fast clicks it would fire late and undo the newer
// state; the newer tween therefore cancels it here.
const latest = new WeakMap();

/** Tween towards a declared state; snaps when the move is not animated. */
export function tw(target, vars, ctx, { duration = DUR, ease = EASE, delay = 0 } = {}) {
  const sig = Object.keys(vars).flatMap((k) => (k === "attr" ? Object.keys(vars.attr).map((a) => `@${a}`) : k)).sort().join();
  const targets = Array.isArray(target) ? target : [target];
  for (const t of targets) {
    if (!t || typeof t !== "object") continue;
    if (!latest.has(t)) latest.set(t, new Map());
    latest.get(t).get(sig)?.kill();
  }
  const tween = gsap.to(target, {
    duration: ctx.animate ? duration : 0, delay: ctx.animate ? delay : 0, ease, overwrite: "auto", ...vars,
  });
  for (const t of targets) if (t && typeof t === "object") latest.get(t).set(sig, tween);
  return tween;
}

/**
 * Show or hide a layer. By default it travels with the direction of the talk. With the beat
 * transition "morph" it only fades, so that shared elements can glide. With "zoom" the portal
 * (actors/portal.js) carries the motion: the old layer clears quickly, the new one appears once
 * the portal has nearly reached its size. With "clear" the old layer fades almost in place and is
 * gone before the new one travels in, so that tall content never crosses the incoming text.
 */
export function presence(el, on, ctx) {
  const was = el.dataset.on === "1";
  if (was === on && el.dataset.on !== undefined) return false;
  el.dataset.on = on ? "1" : "0";
  const kind = ["zoom", "morph", "clear"].includes(ctx.transition) ? ctx.transition : "travel";
  const dist = { travel: TRAVEL, clear: on ? TRAVEL : 50 }[kind] || 0;
  const hidden = { y: (on ? 1 : -1) * ctx.dir * dist };
  const timing = {
    // Travelling layers hand over: the old one has mostly left before the new one arrives.
    travel: on ? { duration: 0.75, delay: 0.3, ease: "power3.out" } : { duration: 0.5, ease: "power2.in" },
    // Forward, the growing portal covers the old layer before it clears; backward, the old layer
    // clears first and the loop is back in place while the portal shrinks onto its controller.
    zoom: ctx.dir > 0
      ? (on ? { duration: 0.45, delay: 0.55, ease: "power2.out" } : { duration: 0.35, delay: 0.5, ease: "power1.in" })
      : (on ? { duration: 0.3, delay: 0.1, ease: "power1.out" } : { duration: 0.25, ease: "power2.in" }),
    morph: {},
    clear: on ? { duration: 0.75, delay: 0.45, ease: "power3.out" } : { duration: 0.35, ease: "power2.in" },
  }[kind];
  if (on) {
    if (ctx.animate && !was) gsap.set(el, hidden);
    tw(el, { autoAlpha: 1, y: 0 }, ctx, timing);
  } else {
    tw(el, { autoAlpha: 0, ...hidden }, ctx, timing);
  }
  return true;
}

/** Split two texts into what they share at the start and the end (whole words) and what differs. */
function diff(a, b) {
  const x = a.split(" "), y = b.split(" ");
  let p = 0, q = 0;
  while (p < x.length && p < y.length && x[p] === y[p]) p++;
  while (q < x.length - p && q < y.length - p && x[x.length - 1 - q] === y[y.length - 1 - q]) q++;
  return { pre: x.slice(0, p).join(" "), suf: q ? x.slice(x.length - q).join(" ") : "",
    from: x.slice(p, x.length - q).join(" "), to: y.slice(p, y.length - q).join(" "), shared: p + q };
}

/**
 * A line of text that is replaced in place. Three cases keep the text that stays on screen still:
 * a headline that is continued (the new part fades in behind the old one), one that is shortened
 * again on the way back, and one in which only a word or two change.
 */
function swapper(box, math) {
  let current = null, node = null;
  return (html, ctx, { steady = false } = {}) => {
    html = html || "";
    if (html === current) return;
    const prev = current;
    current = html;
    if (ctx.animate && node && prev && html) {
      const d = diff(prev, html);
      const plain = (t) => !/[<\\]/.test(t);
      if (html.startsWith(prev) || prev.startsWith(html)) {
        const grow = html.length > prev.length, base = grow ? prev : html, rest = (grow ? html : prev).slice(base.length);
        gsap.killTweensOf(node);
        gsap.set(node, { autoAlpha: 1, y: 0 });
        node.innerHTML = `${base}<span class="more">${rest}</span>`;
        math(node);
        const more = node.querySelector(".more");
        if (grow) gsap.from(more, { autoAlpha: 0, duration: 0.7, ease: "power2.out" });
        else gsap.to(more, { autoAlpha: 0, duration: 0.4, ease: "power2.in", onComplete: () => more.remove() });
        return;
      }
      if (d.shared >= 3 && d.from && d.to && plain(d.from) && plain(d.to) && d.from.length < 28 && d.to.length < 28) {
        gsap.killTweensOf(node);
        gsap.set(node, { autoAlpha: 1, y: 0 });
        node.innerHTML = `${d.pre} <span class="mid"><span class="out">${d.from}</span><span class="in">${d.to}</span></span> ${d.suf}`;
        math(node);
        const mid = node.querySelector(".mid"), [out, inn] = mid.children;
        gsap.fromTo(mid, { width: out.offsetWidth }, { width: inn.offsetWidth, duration: 0.6, ease: EASE, clearProps: "width" });
        gsap.to(out, { autoAlpha: 0, y: -26 * ctx.dir, duration: 0.3, ease: "power2.in" });
        gsap.from(inn, { autoAlpha: 0, y: 26 * ctx.dir, duration: 0.45, delay: 0.22, ease: "power2.out" });
        return;
      }
    }
    [...box.children].forEach((old) => {
      gsap.killTweensOf(old);
      if (!ctx.animate) { old.remove(); return; }
      gsap.to(old, { autoAlpha: 0, y: -22 * ctx.dir, duration: 0.3, ease: "power2.in", onComplete: () => old.remove() });
    });
    node = null;
    if (!html) return;
    const next = document.createElement("div");
    next.className = `swap${steady ? " steady" : ""}`;
    next.innerHTML = html;
    math(next);
    box.appendChild(next);
    node = next;
    if (ctx.animate) gsap.from(next, { autoAlpha: 0, y: 22 * ctx.dir, duration: 0.45, delay: 0.28, ease: "power2.out" });
  };
}

// Route line: the five parts at their share of the 30 minutes (specs.md §8).
const PARTS = ["B", "I", "II", "III", "C", "X"];
export const BUDGET = { B: 6, I: 8, II: 7, III: 5, C: 4 };   // minutes per part
const PLANNED = Object.fromEntries(Object.keys(BUDGET).map((p, i, all) => [p, all.slice(0, i).reduce((s, q) => s + BUDGET[q], 0)]));
const STARTS = Object.values(PLANNED).map((m) => m / 30);

function route(svg) {
  const x = (f) => 96 + f * (1824 - 96 - 180);
  svg.innerHTML = `<line class="rope" x1="96" x2="1824" y1="15" y2="15"/>` +
    STARTS.map((f) => `<circle cx="${x(f)}" cy="15" r="8"/>`).join("");
  const dots = [...svg.querySelectorAll("circle")];
  return (part) => {
    const i = PARTS.indexOf(part);
    dots.forEach((d, k) => { d.classList.toggle("passed", k < i); d.classList.toggle("current", k === i); });
  };
}

export function createStage({ root, beats, actors, math, partNames = {} }) {
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  // index.html?mirror is the slide preview inside the presenter view (see the channel below).
  const mirror = new URLSearchParams(location.search).has("mirror");
  const headline = swapper(root.querySelector("#headline"), math);
  const annotation = swapper(root.querySelector("#annotation"), math);
  const chip = root.querySelector("#chip");
  const hintEl = root.querySelector("#hint");
  const setRoute = route(root.querySelector("#route"));
  let index = -1, pending = null;
  // A headline that is continued by the next beat must not re-wrap when the rest arrives.
  const related = (a, b) => !!a && !!b && a !== b && (a.startsWith(b) || b.startsWith(a));
  // Beats that repeat a headline share its node, so the nearest different headline on each side counts.
  const near = (i, d) => { let j = i + d; while (beats[j] && beats[j].headline === beats[i].headline) j += d; return beats[j]?.headline; };
  const steady = beats.map((b, i) => related(b.headline, near(i, -1)) || related(b.headline, near(i, 1)));

  const fit = () => root.style.setProperty("--s", Math.min(window.innerWidth / 1920, window.innerHeight / 1080));
  window.addEventListener("resize", fit);
  fit();

  // Backup topics (beats with a `topic`) are opened from the overview beat (`hub`) and lead back to it.
  const hub = beats.findIndex((b) => b.hub);
  const lastOfTopic = (i) => !!beats[i].topic && beats[i + 1]?.topic !== beats[i].topic;
  const firstOfTopic = (i) => !!beats[i].topic && beats[i - 1]?.topic !== beats[i].topic;
  let hinting = false;
  function hint(on) {
    if (on === hinting) return;
    hinting = on;
    gsap.to(hintEl, { autoAlpha: on ? 1 : 0, y: on ? 0 : 16, duration: on ? 0.45 : 0.25, ease: "power2.out" });
  }

  /** `far` animates a jump between beats that are not neighbours (into and out of a backup topic). */
  function go(i, animate = true, far = false) {
    i = Math.max(0, Math.min(beats.length - 1, i));
    hint(false);
    if (i === index) return;
    const forward = i > index;
    const ctx = {
      animate: animate && !reduced && index >= 0 && (far || Math.abs(i - index) === 1),
      dir: forward ? 1 : -1,
      // The transition belongs to the beat that is entered when moving forward.
      transition: forward ? beats[i].transition : beats[index]?.transition,
    };
    const beat = beats[i];
    index = i;
    for (const [name, actor] of Object.entries(actors)) actor.to(beat.actors?.[name] ?? null, ctx);
    // A beat may hold its headline back until its animation has made the point (forward only).
    pending?.kill();
    const wait = ctx.animate && forward ? beat.headlineDelay || 0 : 0;
    const setHeadline = () => headline(beat.headline, ctx, { steady: steady[i] });
    pending = wait ? gsap.delayedCall(wait, setHeadline) : null;
    if (!wait) setHeadline();
    annotation(beat.annotation, ctx);
    chip.textContent = beat.chip || "";
    tw(chip, { autoAlpha: beat.chip ? 1 : 0 }, ctx, { duration: 0.4 });
    setRoute(beat.part);
    tw(root.querySelector("#route"), { autoAlpha: beat.route === false ? 0 : 1 }, ctx);
    if (!mirror) history.replaceState(null, "", `#${i}`);
    announce();
  }

  // Forward and back: at the end of a backup topic, the first click shows a hint and the second one
  // returns to the overview; back from the first beat of a topic also returns there.
  function next() {
    if (beats[index].hub) return;
    if (lastOfTopic(index)) { if (hinting) go(hub, true, true); else hint(true); return; }
    go(index + 1);
  }
  function prev() {
    if (firstOfTopic(index) && hub >= 0) go(hub, true, true);
    else go(index - 1);
  }

  // Panels of the overview carry the beat they open.
  root.addEventListener("click", (ev) => {
    const to = ev.target.closest("[data-goto]");
    if (to) { go(Number(to.dataset.goto), true, true); announce(); }
  });

  function replay() {
    const i = index;
    if (i < 1) return;
    go(i - 1, false);
    go(i, true);
  }

  // Presenter view (presenter.html) follows over a BroadcastChannel and can send next / prev.
  // Position of every beat in its part and its scene, for the pace display of the presenter view.
  const first = (i, same) => { let j = i; while (j > 0 && same(beats[j - 1], beats[i])) j--; return j; };
  const pos = beats.map((b, i) => {
    const inPart = beats.filter((c) => c.part === b.part);
    const scenes = inPart.filter((c, k) => k === 0 || c.scene !== inPart[k - 1].scene);
    const s0 = first(i, (a, c) => a.scene === c.scene);
    let s1 = i; while (beats[s1 + 1]?.scene === b.scene) s1++;
    return { click: inPart.indexOf(b) + 1, clicks: inPart.length, sceneNo: scenes.findLastIndex((c) => beats.indexOf(c) <= i) + 1,
      scenes: scenes.length, step: i - s0 + 1, steps: s1 - s0 + 1 };
  });
  const channel = "BroadcastChannel" in window ? new BroadcastChannel("defense-deck") : null;
  const strip = (h) => (h || "").replace(/<[^>]+>/g, "").replace(/\\\(|\\\)/g, "");
  const announce = () => mirror || channel?.postMessage({
    index, total: beats.length, part: beats[index].part, partName: partNames[beats[index].part] || beats[index].part,
    budget: BUDGET[beats[index].part] ?? null, plannedStart: PLANNED[beats[index].part] ?? null, ...pos[index],
    scene: beats[index].scene, headline: strip(beats[index].headline), note: beats[index].note || "",
    // The next scene, announced on the last click of the current one.
    next: beats[index].hub ? "" : lastOfTopic(index) ? "back to the overview" : beats[index + 1]?.scene !== beats[index].scene ? beats[index + 1]?.scene || "" : "",
  });
  // The preview inside the presenter view (?mirror) only follows the deck: it never sends or takes keys.
  if (channel) channel.onmessage = (ev) => {
    const d = ev.data || {};
    if (mirror) { if (d.index !== undefined) go(d.index, true, Math.abs(d.index - index) > 1 && (!!beats[d.index].topic || !!beats[d.index].hub)); return; }
    if (d.cmd === "next") next();
    if (d.cmd === "prev") prev();
    if (d.cmd === "hello") announce();
  };

  // Jump grid (G): the first beat of every scene, for questions.
  const jump = root.querySelector("#jump");
  const firsts = beats.map((b, i) => ({ ...b, i })).filter((b, k, all) => k === 0 || b.scene !== all[k - 1].scene);
  let sel = 0;
  function renderJump() {
    const groups = [];
    firsts.forEach((b, k) => {
      if (!groups.length || groups[groups.length - 1].part !== b.part) groups.push({ part: b.part, items: [] });
      groups[groups.length - 1].items.push({ k, scene: b.scene });
    });
    jump.innerHTML = groups.map((g) => `<section><h3>${partNames[g.part] || g.part}</h3>${g.items.map((it) =>
      `<div class="${it.k === sel ? "sel" : ""}">${it.scene}</div>`).join("")}</section>`).join("");
  }
  function toggleJump(on) {
    if (on) { sel = Math.max(0, firsts.findLastIndex((b) => b.i <= index)); renderJump(); }
    jump.classList.toggle("on", on);
  }

  window.addEventListener("keydown", (ev) => {
    if (mirror) return;
    if (ev.metaKey || ev.ctrlKey || ev.altKey) return;
    const k = ev.key;
    if (jump.classList.contains("on")) {
      if (k === "ArrowDown" || k === "ArrowRight") sel = Math.min(firsts.length - 1, sel + 1);
      else if (k === "ArrowUp" || k === "ArrowLeft") sel = Math.max(0, sel - 1);
      else if (k === "Enter") { toggleJump(false); go(firsts[sel].i, false); announce(); }
      else if (k === "Escape" || k === "g" || k === "G") toggleJump(false);
      renderJump();
      ev.preventDefault();
      return;
    }
    if (["ArrowRight", "ArrowDown", "PageDown", " ", "Enter"].includes(k)) next();
    else if (["ArrowLeft", "ArrowUp", "PageUp", "Backspace"].includes(k)) prev();
    else if (k === "Home") go(0, false);
    else if (k === "End") go(beats.length - 1, false);
    else if (k === "r" || k === "R") replay();
    else if (k === "g" || k === "G") toggleJump(true);
    else if (k === "s" || k === "S") window.open("presenter.html", "presenter", "width=1500,height=950");
    else if (k === "f" || k === "F") document.documentElement.requestFullscreen?.();
    else return;
    announce();
    ev.preventDefault();
  });
  if (!mirror) window.addEventListener("hashchange", () => { go(Number(location.hash.slice(1)) || 0, false); announce(); });

  go(Number(location.hash.slice(1)) || 0, false);
  announce();
  if (mirror) channel?.postMessage({ cmd: "hello" });
  return { go, next, prev, replay, get index() { return index; }, beats };
}
