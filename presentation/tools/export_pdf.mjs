// PDF export of the defense deck (specs.md §7, §9): one vector page per beat that carries content of
// its own, each in its finished state (animations snapped to their end, replays at the end of the episode).
//
// Which beats become pages:
//   * the last beat of every scene (cumulative builds end there, so the page shows everything);
//   * a beat whose headline or annotation is replaced by the next one rather than continued
//     (e.g. the three inflation sizes, the four noise channels, chart A → chart B);
//   * a beat with `pdf: true` in js/deck.js; `pdf: false` drops a beat that the rule would keep.
//
// Needs Node with the global `playwright` package (and its Chromium) and `pdfunite` (poppler) or
// Ghostscript to merge the pages. Run from anywhere:
//
//     node presentation/tools/export_pdf.mjs [out.pdf] [--main]
//
// --main stops at the closing scene (no backup). Default output: presentation/export/defense.pdf.

import { createServer } from "node:http";
import { createRequire } from "node:module";
import { execFileSync, execSync } from "node:child_process";
import { mkdtempSync, mkdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const mainOnly = args.includes("--main");
const out = path.resolve(args.find((a) => !a.startsWith("--")) ?? path.join(ROOT, "export", mainOnly ? "defense-main.pdf" : "defense.pdf"));

const require = createRequire(path.join(execSync("npm root -g").toString().trim(), "/"));
const { chromium } = require("playwright");

// --- static server for presentation/ ------------------------------------------------------------
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
  ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png", ".woff2": "font/woff2",
  ".woff": "font/woff", ".ttf": "font/ttf" };
const server = createServer((req, res) => {
  const file = path.join(ROOT, decodeURIComponent(new URL(req.url, "http://x").pathname));
  if (!file.startsWith(ROOT)) { res.writeHead(403).end(); return; }
  try {
    const body = readFileSync(file);
    res.writeHead(200, { "Content-Type": TYPES[path.extname(file)] ?? "application/octet-stream" }).end(body);
  } catch { res.writeHead(404).end(); }
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
const url = `http://127.0.0.1:${server.address().port}/index.html#0`;

// --- render ---------------------------------------------------------------------------------------
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
page.on("pageerror", (err) => console.error("page error:", err.message));
// Count open fetches, so a page is printed only once a replay has loaded its run.
await page.addInitScript(() => {
  const f = window.fetch;
  window.__pending = 0;
  window.fetch = (...a) => { window.__pending++; return f(...a).finally(() => { window.__pending--; }); };
});
await page.goto(url);
await page.waitForFunction(() => window.deck);
// Print lays the page out anew: pin the stage to the page at its own size instead of scaling it to the window.
await page.addStyleTag({ content: `@page { size: 1920px 1080px; margin: 0; }
  @media print { html, body { width: 1920px; height: 1080px; }
    #stage { left: 0 !important; top: 0 !important; transform: none !important; } }` });

const plan = await page.evaluate((mainOnly) => {
  const beats = window.deck.beats;
  const sceneOf = (b) => b && `${b.part}|${b.topic ?? ""}|${b.scene}`;
  const continues = (a, b) => !a || (b ?? "").startsWith(a);
  const strip = (h) => (h || "").replace(/<[^>]+>/g, "").replace(/\\\(|\\\)/g, "").replace(/&thinsp;/g, " ");
  const end = mainOnly ? beats.findIndex((b) => b.part === "X") : beats.length;
  return beats.slice(0, end < 0 ? beats.length : end).map((b, i) => {
    const n = beats[i + 1];
    const last = !n || sceneOf(n) !== sceneOf(b);
    const replaced = !last && (!continues(b.headline, n.headline) || !continues(b.annotation, n.annotation));
    return { i, keep: b.pdf ?? (last || replaced), scene: b.scene, headline: strip(b.headline) };
  });
}, mainOnly);

const dir = mkdtempSync(path.join(tmpdir(), "deck-pdf-"));
const pages = [];
for (const { i, keep, scene, headline } of plan) {
  await page.evaluate((i) => window.deck.go(i, false), i);
  if (!keep) continue;
  await page.waitForFunction(() => window.__pending === 0);
  await page.evaluate(() => document.fonts.ready.then(() => new Promise((ok) => requestAnimationFrame(() => requestAnimationFrame(ok)))));
  const file = path.join(dir, `${String(pages.length).padStart(3, "0")}.pdf`);
  await page.pdf({ path: file, preferCSSPageSize: true, printBackground: true, pageRanges: "1" });
  pages.push(file);
  console.log(`p. ${String(pages.length).padStart(2)}  beat ${String(i).padStart(3)}  ${scene}: ${headline.slice(0, 70)}`);
}
await browser.close();
server.close();

// --- merge ------------------------------------------------------------------------------------------
mkdirSync(path.dirname(out), { recursive: true });
try {
  execFileSync("pdfunite", [...pages, out]);
} catch {
  execFileSync("gs", ["-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pdfwrite", `-sOutputFile=${out}`, ...pages]);
}
rmSync(dir, { recursive: true, force: true });
console.log(`\n${pages.length} pages from ${plan.length} beats → ${out}`);
