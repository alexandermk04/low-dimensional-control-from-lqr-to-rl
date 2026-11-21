# Defense Presentation: Specification

Living document. Every design, wording and build decision for the defense deck is checked
against this file. When a decision changes, change it here first.

- **Status:** v0.3 (2026-11-13): content pass after the first walk-through (`improvements.md`); see §12.
  v0.2 (2026-11-12). v0.1 came from the interview on 2026-11-07; v0.2 rebuilds the
  presentation layer after the review of the v1 deck: one continuous stage instead of slides, a
  light "Syllabus"-based design, no controls, no logbook panel. Sections marked *(proposed)* are
  open until confirmed.
- **Sources of truth:** `thesis/*.tex` for wording and claims, `code/experiment_results/` for
  numbers, `presentation/structure.md` for the order of content.
- **Deck:** `presentation/index.html`, scenes declared in `js/deck.js`. The v1 reveal.js deck was
  deleted on 2026-11-21.

---

## 1. Context

| Item | Value |
| --- | --- |
| Occasion | Bachelor's thesis defense, TUHH, Data Science Foundations |
| Thesis | *Low-Dimensional Control under Embodiment Constraints: From LQR to Reinforcement Learning* |
| Author | Alexander Michael Kranz |
| Examiners | Prof. Dr. Nihat Ay, Dr. Adwait Datar (also supervisor) |
| Format | 30 min talk, then 15 min questions |
| Date | *open* |
| Language | English (slides and wording identical to the thesis) |
| Setup | Own laptop, two screens: projector shows slides, laptop shows the presenter view |

The audience has read the thesis. The talk does not re-teach it: it retells the argument along
the research question and shows the evidence for each finding.

**Research question** (verbatim, thesis Ch. 1):
> How does enforcing low-dimensional structures in controllers for embodied agents affect their
> performance and robustness to noise?

---

## 2. Language and Wording

### 2.1 Follow the thesis
- Use the thesis wording wherever it exists. Paraphrase only to shorten, never to change a claim.
- The conventions in `Planning/instructions.md` → *Style & Conventions* apply to the slides as well:
  American spelling, no contractions, "we", hyphenated compound modifiers
  ("low-rank policy", "model-free solver"), Title Case for slide section titles.
- Solver names as in the thesis: *TrP, TrS, IdD, IdP, IdS, MfN, MfS* (Ch. 3) and
  *Lin, MLP, StE, ScE, OrB, FcE, PVE* (Ch. 4–5), plus Baseline. Italic in running text, upright in
  charts, tables and legends. The full name appears once, where the solver is introduced.
- Fixed terms (use these words and no synonyms):
  - inflation sizes *base, small, medium, large, pixel* (italic);
  - noise channels: measurement noise, control noise, parametric uncertainty, external disturbance;
  - intensities: *none ≺ weak ≺ standard ≺ strong ≺ divergent*;
  - metrics: suboptimality $S$, relative degradation $\kappa$, absolute degradation
    $\Delta\hat J/\hat J^{*}$, policy size $\lvert K\rvert$, divergence rate $D$;
  - "the clean loop", "the modified loop", "the camera environment", "agent step".
- Chapter numbers on slides are thesis numbers (Ch. 2–6). Code prefixes `ch4_/ch5_/ch6_` are thesis
  Ch. 3/4/5 and never appear on a slide.

### 2.2 How slides speak
- **Headlines state the finding as a full sentence** (assertion–evidence), e.g. "TrS reduces the
  gain to rank 1 at every inflation size", not "Results: True Model".
- One message per scene. The body is evidence (chart, diagram, equation), not paragraphs.
  Besides the headline, a scene carries at most one annotation line (§3.3).
- Claims are only as strong as in the thesis. Tendencies stay tendencies ("tends to", "we observe",
  "cannot be clearly attributed"). Negative results are stated plainly.
- Data-integrity rules carried over from the thesis:
  - unstable controllers and runaway neural policies are counted ("Stable k/10"), never scored;
  - camera-environment noise costs hit the exit-penalty ceiling: no robustness claim from a
    flattening curve without showing the terminated rate next to it;
  - no RL training-time or wall-time claims.

### 2.3 Avoid (the "AI-generated" tells)
- Marketing verbs and filler: *delve, leverage, unlock, harness, seamless, game-changer, journey,
  landscape, cutting-edge, "let's dive in", "in today's world"*.
- Emoji, exclamation marks, rhetorical-question headlines (the research question is the only question).
- Icon grids, "Key takeaways" boxes with icons, gradient text, glassmorphism, glowing blobs,
  stock imagery. Every visual element shows something from the thesis.
- Monospace "code look" for labels. Monospace is reserved for actual code.

---

## 3. Visual Design: "Harbour Light"

The "Syllabus" theme (pale background, white rounded cards, small chips, a dotted connector, at
most three accent colours) in maritime colours that fit the TUHH logo. No dark surfaces, no
gradients, no sharp corners, no photographs.

### 3.1 Tokens

| Token | Value | Use |
| --- | --- | --- |
| `--paper` | `#F5FAFB` | Stage background |
| `--card` | `#FFFFFF` | Cards: 14 px radius, thin `--line` border, very soft shadow |
| `--ink` | `#0B2A3F` | Headline and all text |
| `--muted` | `#5B7183` | Axis text, captions inside diagrams, the chip |
| `--line` / `--dots` | `#DCE8EC` / `#A9CBD3` | Borders, gridlines / dotted connector |
| `--tuhh` / `--tuhh-ink` | `#00C1D4` / `#00768A` | Accent 1 (logo colour): fills / text and thin lines |
| `--deep` / `--deep-soft` | `#1D5C8A` / `#E6F3F6` | Accent 2: secondary marks / soft fills |
| `--buoy` / `--buoy-ink` | `#F2A33A` / `#9A5A0B` | Accent 3: current position, noise, frozen parts, struck findings |

Check contrast again on the actual projector if possible.

### 3.2 Typography
- **One family:** Poppins (400, 500, 600), bundled locally. No serif, no monospace.
- Math: KaTeX, so symbols match the thesis notation.
- **Three sizes** on the 1920 × 1080 stage: headline 56 px semibold, annotation and diagram labels
  30 px, chart text / captions / chip 22–24 px. Nothing below 22 px. The title scene alone uses a
  larger title.
- One text colour (`--ink`); `--muted` only for axes, captions inside diagrams and the chip.

### 3.3 Scene grammar

Every scene shows exactly:
1. **one headline**: a full-sentence finding, at most two lines, always at the same place;
2. **one evidence object** (chart, diagram, replay or equation) that fills the rest of the stage;
3. optionally **one annotation line** below the evidence, and **one chip** (bottom right) with the
   thesis reference ("Fig. 3.3").

- Nothing above the headline: no part indicator, no topic label, no source sentence.
- Direct labels instead of legends wherever possible.
- The position in the talk is shown only by the **route line**: a dotted connector along the bottom
  edge with five buoys (Basics, I, II, III, Conclusions); passed ones turquoise, the current one
  in `--buoy`.
- TUHH logo on the title and the closing scene only.
- Everything that does not fit this grammar goes to the speaker notes or the backup.

### 3.4 Charts
- **All charts are re-plotted** for the deck as SVG, from the stored results, never screenshots of
  thesis figures.
- **Solver colours:** the thesis mapping from `code/experiments/figures/style.py` (Okabe–Ito), so
  every solver keeps the colour the examiners know. Baseline is `--ink`. Only the data carries
  these colours.
- Same conventions as the thesis: box = IQR, line = median, whiskers = 5th–95th percentile,
  outlier points; log axes where the thesis uses them.
- Axis ticks are written the way one would say them ("100k", not "10⁵" on a linear axis). What is
  plotted is named in the annotation line, not in a rotated axis title.
- **No hover.** Every value the talk needs is printed on the chart or appears on a click step.
- Frozen (pretrained) shares are hatched in the solver colour.

---

## 4. Findings

The running list of findings from `structure.md` stays, but only as guided scenes. There is no
panel, no tab and no key for it.

- **End of each part:** one findings scene. Numbered statements in plain text, one per click.
- **Hypothesis:** "Low-dimensional controllers are less affected by measurement noise" is shown alone
  in the middle of the stage in Part I (it rises from the bottom edge and sinks back), pulled up
  again before the explanation, and in Findings I replaced in place by the explanation in `--deep`
  (no strike-through). It is revisited in II and III.
- **Tendencies** are worded as tendencies; no icons or state markers.
- **Conclusions:** all findings gathered under "what we can say" and "what we cannot say".

### 4.1 Draft entries *(to be confirmed, unchanged from v0.1)*
- **I.1** *TrS* converges within ~50 iterations; *TrP* is still short after 450.
- **I.2** *TrS* reduces the gain to rank 1 at every inflation size.
- **I.3** Low-dimensional controllers are less affected by measurement noise. (struck: the gap
  comes from the part of $\tilde K_0$ that full-rank PG cannot remove; revisited in II as an
  insignificant *StE* tendency; not observed in III)
- **I.4** Without a model, the identification-based solvers come close to the optimum; the model-free
  ones need more iterations and perform worse.
- **I.5** Low degradation under control noise can mean a barely acting controller (*MfS*).
- **II.1** A low-dimensional latent state neither improves nor hurts performance (*OrB* ≈ *FcE*).
- **II.2** *StE* performs similarly to the large controllers with > 90 % fewer parameters.
- **II.3** Under control noise, more trainable parameters keep the controller slightly more robust. (tendency)
- **III.1** *FcE* is unbeaten on the clean loop; the bottleneck of *OrB* does not help.
- **III.2** Encoding all relevant states matters: *PVE* encodes velocity ($R^2 \approx 0.68$), *ScE* does not.
- **III.3** Under noise, many episodes end with a screen exit, so costs hit a ceiling. (caveat)

---

## 5. Motion

The talk is one continuous piece, not a sequence of slides.

- **Persistent stage:** one fixed 1920 × 1080 stage. Elements ("actors") live on the stage; a scene
  only declares which actors are visible and in which state. A click tweens from one declaration to
  the next (about 0.8 s, one easing) and is reversible with the back key.
- **Recurring actors:**
  - *Headline:* fixed position, the text swaps in place.
  - *Loop diagram:* built in Basics; Part I zooms into its controller block; Part II turns the
    controller into the actor network; Part III replaces lift and projection by camera and thruster
    ring; the conclusions zoom back out.
  - *Solver names and chart marks:* keep their identity between scenes and glide to their new
    place (architecture rows → bars, bars → boxes, clean → noise).
- **Travel** between unrelated scenes: outgoing content leaves in the travel direction while the
  next arrives. No cut, no fade to white.
- Build-ins inside a scene are click steps. Motion carries meaning; no decorative loops.
- `prefers-reduced-motion` and the PDF export snap to the end states.

---

## 6. Animated Elements

**No controls in the talk:** no buttons, dropdowns, sliders or hover. Everything advances with the
clicker; `R` replays the animation of the current scene.

| Element | Where | What it does |
| --- | --- | --- |
| Loop diagram | Basics | Built step by step: loop, lift and projection, inflation sizes, the four noise entry points with their equations |
| Scripted simulation | Basics, Part I, backup | Planned, repeatable runs of the double integrator (fixed seed): $K^{*}$ on the clean loop and under noise; *MfS* against $K^{*}$. More runs in the backup |
| Architectures | Part II | Drawn as in thesis Fig. A.1 (layer height by width; trained / frozen / fixed), one architecture per click |
| Camera replay | Part III | Two panes: true motion, and the 96 × 96 frame the agent receives (clean, then with the measurement noise the agent saw). Plays on entry |
| Charts | Parts I–III | Step-wise builds; channels and metrics change on click |

**Fidelity rule:** anything that shows a result (camera replays, noise levels) uses exported data
from the real runs. A frame rendered in JS must match `pixel_render.py` for the same state. The
scripted simulation in the talk is annotated only with "Position of the mass over time; *base*
inflation" (decision of 2026-11-21); the speaker says that it is a simulated episode.

---

## 7. Presenter Setup and Q&A

- **Presenter view** on the laptop: speaker notes, current and next slide, elapsed time, and the
  remaining time against the part budget (§8).
- **Keys:** next / previous (clicker), `R` replay, `G` jump grid of all scene titles including the
  backup (for questions), `S` presenter view.
- **Backup slides** after the closing slide, not counted in the 30 min. The click after the closing
  slide opens an **overview** with one panel per topic; a mouse click on a panel opens the topic, the
  arrows step through it, and at its end a hint appears ("click forward again to return to the
  overview") before the next click returns there. Back from a topic's first slide also returns to the
  overview. Backup headlines carry no "Backup:" prefix.
  - full proof of the measurement-noise effect on full-rank PG (thesis appendix);
  - noise calibration ($\kappa_\ell$, $\sigma$ per channel), test protocol, convergence rule;
  - hyperparameter sweeps (learning rate, $\lambda$ of S-PI, identification length, sample size);
  - per-channel results not shown in the main talk;
  - PPO architecture details and parameter counts;
  - prepared answers to likely questions (§10).
- Further **scripted simulations** in the backup.
- Runs fully offline from the laptop. A PDF export exists as a fallback.

---

## 8. Structure and Timing

Order follows `structure.md` (initial, will be refined). Time budget: **6 / 8 / 7 / 5 / 4 min**.

| Part | Thesis | Budget | Content |
| --- | --- | --- | --- |
| Title + Basics | Ch. 1–2 | 6 min | Motivation and research question; state-space model, gain, LQR; the modified loop (inflation and the four noise channels); our choices ($\tilde Q = I$, $\tilde R = I$, where each acts, $x_0$ box, $\tilde K_0$); metrics |
| I · LQR Solvers | Ch. 3 | 8 min | Model-based vs. model-free solvers; true model results; identified-model and model-free results; why measurement noise affects full-rank PG more (sketch + data, proof in backup); recap |
| II · Reinforcement Learning | Ch. 4 | 7 min | Short PPO intro; extractor architectures and how they work; policy sizes under *large*; results with and without noise; recap |
| III · Perception | Ch. 5 | 5 min | Scaling to *pixel* (brief: what we took from it); the camera environment (true motion vs. what the agent sees); encoder quality ($R^2$ of the latents); noise results with screen exits; recap |
| Conclusions | Ch. 6 | 4 min | Final logbook: what we can and cannot say; what we would do differently now; improvements and future experiments |

Speaker notes are written in English, in the thesis wording.

### 8.1 Scene outline *(draft v2; steps in brackets)*

| Part | Scenes |
| --- | --- |
| Basics | Title · Motivation [→ research question] · Double integrator and LQR [system → cost → K*] · Modified loop [lift and projection → sizes] · Noise channels [four entry points] · Noise intensities (κ ladder) · Scripted simulation [clean → *standard* → *divergent*] · Our choices, on the loop [Q̃, R̃ → x₀ box → K̃₀] · Metrics [S → κ → ΔĴ/Ĵ*] |
| I | Zoom into the controller: solver map [by column] · Convergence [TrP → TrS] · Rank 1: policy size [→ suboptimality] · True model under noise [measurement → control] · Without the model [identified → model-free] · Barely acting controller [boxes → trajectories] · Frozen part of K̃₀ [equation → numbers] · Findings I |
| II | PPO (actor and critic on the loop) · Architectures [one per click] · Parameters [total → trained by PPO → "> 90 % fewer"] · Results without noise [by size] · Control noise [κ → absolute] · Measurement noise · Findings II |
| III | *Pixel* inflation · Camera replay [FcE → PVE] · Results [suboptimality → probe R²] · Noise and screen exits [measurement → parametric] · Replay under noise [clean frame → noisy frame] · Findings III |
| Conclusions | All findings: can say / cannot say · Done differently [→ future experiments] · Closing |
| Backup | Proof [lemma → cost under noise] · σ table · protocol and PPO setup · thrusters [ring → effectiveness → allocation → calibration → waste] · extractor assumptions · N4SID [steps → settings] · further scripted simulations (still open: sweeps, remaining noise channels) |

---

## 9. Technical Build

- **Stage engine:** plain JS modules with GSAP for the tweens: `js/stage.js` (scaling, sequencer,
  headline, route line, jump grid) and one module per actor in `js/actors/`. Scenes are declared in
  `js/deck.js` as a flat list of click steps ("beats").
- **Presenter view:** `presenter.html` (key `S`): notes, timer and the next headline; it follows the
  deck window over a BroadcastChannel and can drive it.
- **Libraries** (pinned, bundled in `presentation/vendor/`): GSAP 3.13.0, KaTeX 0.16.22 (with
  auto-render), D3 7.9.0. Fonts: Poppins from `@fontsource/poppins` 5.2.5 in
  `assets/fonts/`.
- **Exports:** `tools/export_data.py` (charts, checked against `thesis/generated/`) and
  `tools/export_camera.py` (camera replays, re-run from the stored `ch6_perception` policies and
  checked against the stored trajectories; reference frames for the JS renderer, verified with `?check`).
- **Canvas:** 1920 × 1080 (16:9), scaled to the screen.
- **Data:** a Python export script reads `code/experiment_results/` through the same aggregation
  and filters as the thesis figures (`experiments/figures/aggregate.py`, `tables.py::usable`) and
  writes compact JSON to `presentation/data/`. Every exported number is cross-checked against the
  tables in `thesis/generated/`.
- **Running:** a local static server (`python -m http.server` from `presentation/`).
- **PDF fallback:** screenshots of every scene's end state.

Layout:

```
presentation/
├── specs.md            this file
├── structure.md        content order (initial)
├── index.html          the deck (v2)
├── presenter.html      presenter view
├── css/harbour.css     tokens, stage, components
├── js/stage.js         engine
├── js/deck.js          all scenes and click steps
├── js/notes.js         speaker notes
├── js/actors/          title, loop, portal, grid, arch, tags, params, plot, list, sim, replay, mass,
│                       callout, setup, overview
├── js/camera.js        JS port of the rasterizer (used by the replay)
├── js/sandbox.js       double-integrator simulation (used by the scripted simulation)
├── data/               exported JSON (generated)
├── assets/             TUHH logos (cropped SVG), fonts
├── vendor/             GSAP, KaTeX, D3 (pinned)
└── tools/              export scripts
```

---

## 10. Q&A Preparation (to be filled)

Likely questions, each with a backup slide:
- Why the double integrator, and why these inflation sizes?
- Why exclude unstable controllers, and does it bias the results? (thesis: Limitations)
- Why is the noise calibrated on *base* and not per size? (control-noise ratio drops to 6.62 at *large*)
- Why does *StE* need N4SID, and how would it scale?
- Why does *ScE* fail in the camera environment? (velocity not encoded)
- What would you change in the camera setup? (anti-aliasing, more stacked frames, calibrated learning rates)
- How significant are the RL tendencies given the seed spread?

---

## 11. Open Points

1. Defense date and room (projector resolution, light conditions). -> not known yet
2. Review of the full v2 deck: wording of the new headlines and annotations, pacing against 6/8/7/5/4.
3. Findings entries and the "can say / cannot say" lists (§4.1). -> drafted, to be confirmed
4. Backup: hyperparameter sweeps and the remaining noise channels are not built yet (proof, thrusters,
   extractor assumptions and N4SID were added on 2026-11-14).
5. PDF fallback is not built yet.
6. ~~Delete the v1 files once they are no longer needed.~~ Done 2026-11-21.

---

## 12. Decisions of the content pass (v0.3)

- **Headlines** may be short labels where the scene is an introduction ("The double integrator",
  "Getting to know the solvers"). A headline can be continued by a later click (the rest fades in
  behind it), run on into the next scene with "…", or be held back until the animation of its beat
  has made the point (`headlineDelay`).
- **Chips** (thesis references) only in Parts I–III; none in Basics and Conclusions.
- **Text colours:** explanatory lines under equations and replaced findings use `--deep`, not `--buoy-ink`.
- **Log axes** are labelled 1, 10, 10², 10³, …; axes over one or two decades also get 2 and 5.
- **Noise entry points:** a channel is named only on the click that introduces it; afterwards its dot stays.
- **Curves that make a point** (convergence, control input) are drawn slowly and named at their end.
- **R² of the linear probes** is shown as boxes over the ten seeds with the mean printed, not as
  mean ± std bars (the whisker reached above 1). *(to be confirmed)*
- **Backwards:** stepping back shows finished states (no replays, no re-drawing), and a newer tween
  cancels a delayed older one, so fast clicking cannot leave layers behind.
- New actors: `mass` (double integrator on its rail), `callout` (hypothesis), `setup` (thrusters and
  the two stacked frames).

### 12.1 Second walk-through (2026-11-14)

- A headline that is repeated over several beats and then continued keeps its line breaks (the
  stage looks past identical headlines for the continuation).
- Rows of the equation list are centred as a whole; parenthesised solver names never break inside,
  and list rows avoid orphaned last words (`text-wrap: pretty`).
- A chart that arrives by travel or zoom starts empty; marks only glide between charts on a
  "morph" transition (fixes the reversed boxes from Findings II to *Pixel* inflation).
- The frozen-gain scene explains in three steps why the part only acts under measurement noise:
  clean observation in the range of \(U_1\) → noise outside it → cost per step.
- Title scene credit line: "Design and animations created with Claude Code, Design Idea from SlideSpeak".
- Thruster calibration on the backup slide: peak demand 17.1 m/s² of the agent-rate optimal gain over
  the corners of the \(x_0\) box (computed with `check_thrust_calibration`), × 1.5 → 26 m/s².

### 12.2 Third walk-through (2026-11-21)

- Title credits: two right-aligned lines, one per origin ("Design and animations created with Claude
  Code" / "Design Idea from SlideSpeak").
- Motivation annotation: "Number of neurons" (the log axis speaks for itself).
- New beat transition `clear`: the old layer fades almost in place and is gone before the new one
  travels in. Used for the bars → research question and for the loop with the weights → initial
  states, so that no outgoing content crosses the incoming text.
- Noise channels headline: "Noise is applied to the loop at four points"; the label "external
  disturbance" sits below and right of its entry point, clear of the plant block.
- Convergence headline: "*TrP* stops after 450 iterations".
- Replay under noise: both beats keep the annotation "*PVE* under measurement noise at *divergent*, …".
- Backup: overview with panels per topic, opened by mouse (§7).
- The backup simulations match the main one: same annotation, no "illustrative" chip.
- Test protocol reference corrected to Sec. 2.3.3 (was 2.4).
