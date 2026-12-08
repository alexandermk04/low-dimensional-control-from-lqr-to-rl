# Defense Presentation: Specification

Living document. Every design, wording and build decision for the defense deck is checked
against this file. When a decision changes, change it here first.

- **Status:** v0.5 (2026-12-07): presenter view and new motivation scene; see §12.6. v0.4 (2026-12-06): restructure after the meeting with the supervisor (audience without a control
  background, fewer formulas); see §12.4. v0.3 (2026-11-13): content pass after the first walk-through (`improvements.md`); see §12.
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
| Date | December 8, 2026 |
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
gradients, no sharp corners, no photographs (one exception: the clip and photo of the motivation scene, §12.6).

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
  plotted is named by a short horizontal label at the top of the y-axis (v0.4, replaces the annotation
  line for this); the annotation keeps only the context (inflation size, intensity, seeds).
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
- **I.1** With and without the true model, S-PI reduces the gain to rank 1 (*TrS*, *IdS*). (v0.4; the *TrS* convergence moved to the backup)
- **I.2** Without a model, the identification-based solvers come close to the optimum; the model-free
  ones need more iterations and perform worse.
- **I.3** Low-dimensional controllers are less affected by measurement noise. (replaced: the gap
  comes from the part of $\tilde K_0$ that full-rank PG cannot remove; revisited in II as an
  insignificant *StE* tendency; not observed in III)
- **I.4** Low degradation under control noise can mean a barely acting controller (*MfS*).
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
clicker; `R` replays the animation of the current scene. Exception (2026-12-07): the backup simulation, where channel
and intensity are picked with the mouse and a play control starts the run.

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

- **Presenter view** on the laptop in fullscreen (v0.5): the current slide as a live preview, the cues of the
  scene (current click highlighted), the next scene name on the last click, the full clock against 30:00, and for
  the current part its clicks done / total, its time spent against its budget (§8) and the pace (ahead / behind
  the plan at this click).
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

Speaker notes are cues, not text (v0.5): per scene at most five bullets, each a number or one to five words, in
`js/notes.js`, keyed by scene. A line starting with ">" opens the bullets of the next click; a line starting
with "!" is a highlighted reminder (an acronym to explain, "→ backup", "back to this later", a caveat).

### 8.1 Scene outline *(v0.4, 2026-12-06; steps in brackets)*

| Part | Scenes |
| --- | --- |
| Basics | Title · Motivation [passive walker → falling humanoid → headline → research question] · LQR [system and feedback → Kalman (1960) → cost → computed from A, B, Q, R] · Low-dimensional dynamics [one bow-tie: nature → self-driving car] · Double integrator [rail → model] · Inflated loop [loop → lift and projection, schematic, no size, no annotation] · Agenda [vertical line with one dot per part] · Noise channels [four entry points] · Noise intensities (κ ladder) · Cost weights [on the loop → three-row derivation of the cost] · Metrics [S → \|K\| → κ → ΔĴ/Ĵ*] |
| I | Solver map [by column → true-model column dimmed] · Without the model [policy size → identified → model-free] · Measurement noise [IdS vs IdP → hypothesis] · Barely acting controller [κ boxes → rail and control input] · Multiplicative control noise [κ chart left, formula right] · Hypothesis again · Frozen part [K̃₀ and the range → clean observations → noisy observation → numbers] · Findings I |
| II | PPO (deterministic actor on the loop) · Architectures [all at once] · Parameters [total → trained → "> 90 % fewer"] · Results without noise (*large*) · Control noise [κ → absolute] · Measurement noise · Findings II |
| III | *Pixel* inflation · Camera environment [loop → setup] · PVE architecture · Results · PVE on the clean loop (replay) · What the latent states encode [position → velocity → control] · Encoding overview (grouped by controller, p / ṗ / p̈) · Noise and screen exits [measurement → parametric] · FcE under measurement noise [clean → *standard* → *divergent*, earlier runs faint, agent view] · Findings III |
| Conclusions | All findings: can say / cannot say · Done differently [→ future experiments] · Closing |
| Backup | With the true model [convergence → rank 1 by size → noise] · LQR and setup details [K* → x₀ and K̃₀] · Frozen part in formulas [lemma → cost → S-PI shrink step by step] · σ table · PPO [where it is used → actor and critic → clipped objective] · protocol and PPO details (activations) · thrusters · extractor assumptions · N4SID [data → schematic → Hankel windows (h = 2) → schematic → change of basis → settings] · simulation [channel and intensity picked, then played] |

---

## 9. Technical Build

- **Stage engine:** plain JS modules with GSAP for the tweens: `js/stage.js` (scaling, sequencer,
  headline, route line, jump grid) and one module per actor in `js/actors/`. Scenes are declared in
  `js/deck.js` as a flat list of click steps ("beats").
- **Presenter view:** `presenter.html` (key `S`): slide preview, cues, clock and pace; it follows the
  deck window over a BroadcastChannel and can drive it. The preview is the deck itself in `index.html?mirror`,
  which only follows the channel (no keys, no messages). Part budgets live in `BUDGET` in `js/stage.js`.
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
- **PDF export:** `node tools/export_pdf.mjs [out.pdf] [--main]` prints every beat with content of its own
  in its end state as a vector page (last beat of each scene, plus beats whose headline or annotation is replaced
  rather than continued; `pdf: true/false` on a beat overrides). Output: `export/defense.pdf`, `--main` without backup.

Layout:

```
presentation/
├── specs.md            this file
├── START.md            how to start the deck and the presenter view
├── structure.md        content order (initial)
├── index.html          the deck (v2)
├── presenter.html      presenter view
├── css/harbour.css     tokens, stage, components
├── js/stage.js         engine
├── js/deck.js          all scenes and click steps
├── js/notes.js         speaker notes
├── js/actors/          title, loop, portal, grid, arch, tags, params, plot, list, sim, replay, mass,
│                       callout, setup, overview, flow (backup schematics), clip (PPO objective)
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
5. ~~PDF fallback is not built yet.~~ Built 2026-11-22 (`tools/export_pdf.mjs`, §9).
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

### 12.4 Restructure after the supervisor meeting (2026-12-06)

- **Audience:** one examiner has no control-theory background. LQR is introduced on its own scene right after
  the research question: the cost stays, the formula for \(K^{*}\) moves to the backup, and the scene says in words
  that LQR is widely used and how it works. Every main scene must carry one message; otherwise it goes to the backup.
- **Order after the research question:** LQR → low-dimensional dynamics (body and camera bow-tie) → double integrator
  (widely studied, lets us understand the system) → inflated loop (one schematic beat, no size numbers) → agenda
  (LQR, RL, visual RL) → noise.
- **Motivation:** both neuron bars appear together; the headline follows on the next click.
- **Inflation sizes:** *small* and *medium* no longer appear in the main talk (only *large* and *pixel*).
- **Cost weights:** with \(\tilde Q = I\) and \(\tilde R = I\), the stage cost is the squared L2 norm of the noise-free
  observation and of the applied control. Initial states and \(\tilde K_0\) move to the backup ("LQR and setup details").
- **Metrics:** the policy size \(\lvert K \rvert\) (thesis Def. "Policy size") joins the metrics scene.
- **Part I** starts from the identified model; the *TrP*/*TrS* results move to a backup topic, and the talk states that
  they show the same trends. The hypothesis is raised on *IdS* vs *IdP* under measurement noise.
- **Barely acting controller:** the stored clean-loop trajectories (seed 836, *large*) as a rail with the mass and the
  control input underneath (*MfS*, then *IdD*), with the multiplicative control-noise formula as the annotation.
- **Frozen part:** formulas to the backup; the main scene shows the observation space as a plane, the range of the lift
  as a line, clean observations on it and a noisy one leaving it, then the \(\lVert \tilde K P_\perp \rVert_F\) bars.
- **PPO:** the actor on the loop is deterministic (\(v_k = \pi_\theta(y_k)\)), also in the camera loop; all architectures
  appear at once; the activations are listed in the backup (PPO details).
- **Part III:** a PVE architecture scene; the clean replay of *PVE* stays to show that it barely acts; the probe gets
  two scenes (optimal control alone, then position / velocity / control per architecture); the noise replay is *FcE*
  on the clean loop, at *standard* and at *divergent*, always with what the agent sees.
- The scripted simulation of \(K^{*}\) under measurement noise moves to the backup simulations.

### 12.5 Text reduction (2026-12-06)

- LQR scene: four rows without explanation lines (system, "Widely used since Kalman (1960)", cost,
  "Optimal gain can be computed from A, B, Q, R directly").
- Bow-tie: headline "Underlying system dynamics are often low-dimensional"; one row whose labels switch from
  nature (internal state, synergies) to a self-driving car (high-dimensional image, dynamics, many actuators).
- Headlines reduced to labels: "The double integrator", "*IdS* reduces the gain rank to 1"; the cost-weights scene keeps
  its headline and shows the derivation over three rows instead of an explanation line.
- No explanation lines under the policy size or the inflated loop; the faded true-model column carries no text.
- The control-noise formula sits on its own scene next to the κ chart; the replay of *MfS*/*IdD* names only the
  clean loop, *large* inflation and the seed.
- Probe: position, velocity and control as single charts, then one chart grouped by controller.
- FcE replay: the earlier runs stay as faint lines (clean loop in `--tuhh-ink`, *standard* in `--deep`, *divergent* in `--buoy`).
- Headlines (2026-12-06, later): "What we will look at today" (agenda), "The effect of multiplicative noise",
  "The effect, shown by our data" (frozen-part bars), "*FcE* and *PVE* encode all, yet *PVE* performs far worse".
- The bow-tie labels hand over column by column (old label lifts out, new one rises in), and the trapezoids reshape.
- The *PVE* replay follows the camera results ("*FcE* stays unbeaten").

### 12.6 Presenter view and motivation (2026-12-07)

- **Presenter view:** the deck runs extended on the projector, so the presenter view shows the current slide itself.
  Notes are reduced to cues (§8). A pace bar per part: clicks done / total and time spent / budget; the full
  clock stays. Laid out for the MacBook screen in fullscreen.
- **Motivation:** the human brain and fruit fly bars are replaced by the passive-walker example of the thesis
  (Sec. 2.4), without neuron counts. Click 1: the Webots animation `Passive_dynamic_walker.gif` by Stpedraz (Wikimedia
  Commons, CC BY-SA 4.0), labelled "Passive dynamic walker (McGeer), 1990". Click 2: the AP clip of the humanoid AIdol
  (Idol, Moscow) falling at its debut on 11 Nov. 2025 (footage Moscow News Agency), cropped from a screen recording to
  `assets/motivation/humanoid-fall.mp4` and cut to the walk and the fall (3.2 s, from 0.75 s), looping. Click 3: the headline. ASIMO and the Unitree G1 were considered and dropped.

### 12.7 Backup revision (2026-12-07)

- **Frozen part:** the scene "in three steps" is dropped; the lemma and the cost proof show the same steps in full.
- **PPO** gets its own topic (Sec. 4.1.1): where it is used (legged robots, Rudin et al. 2022; dexterous hand, OpenAI 2020;
  drone racing, Kaufmann et al. 2023, the examples the thesis cites), actor and critic as a schematic built in three clicks
  (actor and environment → critic → advantage), and the clipped objective drawn over the ratio for Â > 0 and Â < 0.
- **N4SID:** the data collection and the change of basis stay as equations; projection, SVD and the fit are one schematic
  (data → Hankel matrices → projection and SVD → least squares), so that it is clear where the matrices come from.
- **Simulations:** one interactive scene instead of the scripted runs: channel and intensity are picked with the mouse,
  play runs \(K^{*}\) against the clean loop; the legend sits above the plot (the long channel names were cut off at the
  right edge). The presenter preview and the PDF show the clean loop only.
- (later) The S-PI step of the cost proof has its own scene: SVD of the gradient step → soft-thresholding as a sum of
  rank-1 terms → \(P_\perp\) onto the right singular vectors → orthonormal \(\Phi\) leaves only \(i = l\) →
  \(s_i \le \chi_i\) → the lemma removes the gradient part.
- (later) N4SID: after the first click of the schematic, the Hankel matrices are built from the trajectory strip for
  \(h = 2\) (one window per column, shifted by one step; upper half past, lower half future).
- (later) PPO is stochastic in training (Gaussian, learned state-independent \(\sigma\), initial log std \(-2\)) and
  deterministic in the tests (`deterministic=True`, the mean); the actor box states the Gaussian.
