// Speaker notes: cues only (specs.md §7). Per scene at most five bullets of a number or one to five words;
// the rest the speaker says from memory. deck.js passes the key to start().
//
//   "text"   a bullet of the current click
//   ">text"  the first bullet of the next click (the presenter view highlights the bullets of the current click)
//   "!text"  a highlighted reminder: an acronym to explain, "back to this later", a caveat

export const NOTES = {
  // --- Basics --------------------------------------------------------------------------------------
  title: [
    "Welcome",
    "Examiners: Ay, Datar",
  ],
  motivation: [
    "McGeer 1990: no control",
    ">30 years later: much better?",
    ">Body does the work",
    ">Robotics: ever larger models",
    "Memory, energy, sim-to-real",
  ],
  lqr: [
    "!LQR = Linear Quadratic Regulator",
    ">Kalman 1960",
    ">Cost: distance + effort",
    ">K* directly, no training",
    "!Formula → backup",
  ],
  bio: [
    "Nature: few internal states",
    "Muscle synergies",
    ">Car: image → few states",
  ],
  di: [
    "Unit mass on a rail",
    "Position + velocity",
    ">h = 0.01 s",
    "Optimum known",
  ],
  inflate: [
    "u = −Kx, 2 states",
    ">Lift U₁, projection U₂",
    "large: 200 in, 100 out",
    "!K* needs only rank 1",
  ],
  agenda: [
    "I: linear gains",
    ">II: neural networks",
    "!PPO = Proximal Policy Optimization",
    ">III: camera + thrusters",
  ],
  noiseChannels: [
    "Measurement: what it sees",
    ">Control: multiplicative",
    ">Parametric: A, B",
    ">Disturbance: slow sine",
  ],
  intensities: [
    "×1.2 / 1.5 / 3 / 10",
    "Calibrated on base",
    "!large, control: only 6.62",
  ],
  weights: [
    "Q̃: clean observation",
    "R̃: noisy control",
    ">‖y‖ = ‖x‖",
    "!x₀, K̃₀ → backup",
  ],
  metrics: [
    "S: vs. K*, same noise",
    ">|K| of K*: 301",
    ">κ: vs. own clean cost",
    ">ΔĴ/Ĵ*: in units of Ĵ*",
  ],

  // --- Part I ---------------------------------------------------------------------------------------
  solvers: [
    "Zoom into controller",
    ">True model: TrP, TrS",
    ">N4SID model: IdD, IdP, IdS",
    ">Model-free: MfN, MfS",
    ">!True model → backup, same trends",
  ],
  withoutModel: [
    "IdS: 301, rank 1",
    "!S-PI = Structured Policy Iteration",
    ">IdD ≈ optimum, no iterations",
    ">MfN 610 it., MfS S ≈ 6",
  ],
  measurement: [
    "IdS 8.85 · IdP 9.26",
    "Baseline 8.97",
    ">!Hypothesis: back to it later",
  ],
  mfs: [
    "MfS κ ≈ 1.35 · Baseline 6.6",
    ">Seed 836, clean",
    ">IdD: acts properly",
  ],
  multNoise: [
    "Noise ∝ control",
    "Small input → little noise",
  ],
  hypothesisAgain: [
    "Really low dimension?",
  ],
  frozen: [
    "K⊥: invisible to plant",
    ">Clean: zero gradient",
    ">Noise leaves range",
    ">PG 0.5 · S-PI 0.04",
    "!Proof → backup",
  ],
  findings1: [
    "S-PI: rank 1",
    ">Identification works",
    ">Hypothesis …",
    ">… replaced: K⊥",
    ">MfS: barely acting",
  ],

  // --- Part II --------------------------------------------------------------------------------------
  ppo: [
    "Gain → actor network",
    "!Trained stochastic, tested on the mean",
    "!Details → backup",
  ],
  arch: [
    "Lin, MLP: plain",
    "StE: frozen N4SID",
    "ScE: robotic priors",
    "OrB: fixed projection to 2",
    "FcE: OrB without bottleneck",
  ],
  params: [
    "StE ≈ 11k · FcE, OrB > 300k",
    ">ScE: 94 % frozen",
    ">StE: > 90 % fewer",
  ],
  results: [
    "OrB 0.44 · FcE 0.49 · StE 0.71",
    "Lin worst",
    "!Unstable seeds: counted only",
  ],
  controlNoise: [
    "FcE 5.08 · Baseline 6.62",
    "Opposite of Part I",
    ">Lin 42.2",
    "!Tendency only",
  ],
  measurementRL: [
    "StE 3.80 · FcE 3.81",
    "MLP 19.1",
    "!Hypothesis: not significant",
  ],
  findings2: [
    "Latent: no effect",
    ">StE: > 90 % fewer",
    ">More parameters, more robust",
    ">Hypothesis: tendency only",
  ],

  // --- Part III -------------------------------------------------------------------------------------
  pixel: [
    "large: on par",
    ">pixel: FcE 2.45 · OrB 7.86",
    "Own setup needed",
  ],
  camera: [
    "96 × 96, 2 frames",
    "0.3 s per action",
    ">256 thrusters",
    "!Pixel change only > 0.83 m/s",
  ],
  pve: [
    "!PVE = Position-Velocity Encoder",
    "Position per frame",
    "Velocity: difference",
    "Frozen, small actor",
  ],
  resultsCamera: [
    "!Oracle = K* on true state",
    "FcE best",
    "Trained: ScE 0.3 %, PVE 1.7 %",
  ],
  pveReplay: [
    "4× speed, seed 836",
    "Drifts right",
    "Thrust wasted in null space",
  ],
  probe: [
    "R² of linear probe",
    "OrB 0.10",
    ">FcE 0.79 · PVE 0.68 · ScE 0.01",
    ">PVE 0.95 · FcE 0.60",
  ],
  probeAll: [
    "PVE: small actor",
    "ScE: no velocity",
    "OrB: control only",
  ],
  exits: [
    "Measurement: FcE, OrB 66 %",
    ">ScE 52 % at weak",
    "!Flat curve ≠ robust",
  ],
  fcReplay: [
    "Clean: at rest",
    ">standard: slightly off",
    ">divergent: lost",
    "66 % leave the view",
  ],
  findings3: [
    "FcE unbeaten",
    ">Velocity matters",
    ">Screen exits: ceiling",
    ">Hypothesis: not observed",
  ],

  // --- Conclusions ----------------------------------------------------------------------------------
  conclusions: [
    "Can: rank 1, StE, no bottleneck",
    ">Cannot: robustness claim",
    "!RL: tendencies only",
  ],
  outlook: [
    "Learning rates, camera",
    "Extractor vs. actor",
    ">Humanoid, real setup",
  ],
  closing: [
    "Thank you",
    "!Next: backup overview (mouse)",
  ],

  // --- Backup ---------------------------------------------------------------------------------------
  overview: [
    "Click a panel",
  ],
  convergence: [
    "TrP: still short at 450",
    ">TrS: ≈ 50 iterations",
  ],
  rank1: [
    "TrS 301 · TrP 20,000",
    ">≥ 10× better S",
  ],
  trueNoise: [
    "TrS 8.87 · TrP 8.95",
    ">Control: TrP 6.49",
  ],
  lqrBackup: [
    "!DARE = Discrete Algebraic Riccati Eq.",
    ">K* from P",
    ">Q = R = I",
  ],
  setupBackup: [
    "x₀: [−10, 10] × [−1, 1]",
    ">K₀ = [0.1, 0.5], ρ ≈ 0.9975",
    "‖K⊥‖ = 0.5",
  ],
  proofLemma: [
    "Split gain",
    ">Clean stays in range",
    ">Correlation × P⊥ = 0",
    ">Gradient × P⊥ = 0",
    ">Part stays fixed",
  ],
  proofCost: [
    "Noise outside range",
    ">Cross terms vanish",
    ">IdP: Ĉ for U₁",
  ],
  proofShrink: [
    "SVD of gradient step",
    ">Soft-threshold, rank-1 sum",
    ">P⊥ onto Ψ",
    ">Φ orthonormal: i = l only",
    ">s_i ≤ χ_i",
    ">Lemma: gradient part 0",
  ],
  sigma: [
    "Calibrated on base",
  ],
  ppoUse: [
    "Most used in robotics",
    "Walking, hands, drones",
  ],
  ppoAC: [
    "Training: Gaussian, test: mean",
    ">Critic: expected return",
    ">Advantage: better than expected?",
  ],
  ppoClip: [
    "Ratio new / old",
    ">Flat: no gradient, ε = 0.2",
    ">KL stop at 0.03",
  ],
  protocol: [
    "10 seeds × 100 episodes",
    "γ = 0.999",
  ],
  ppoDetails: [
    "Actor 64-64 tanh",
    ">Lin: one layer",
    ">StE: linear Ĉᵀ",
    ">ReLU extractors",
  ],
  thrusters: [
    "cos(πi/256)",
    "Least-norm allocation",
    "17.1 × 1.5 → 26 m/s²",
    "!Null space: charged, no motion",
  ],
  extractors: [
    "StE: linear system",
    "ScE, PVE: robotic priors",
    "OrB: random projection",
    "FcE: none",
  ],
  n4sid: [
    "One excited trajectory",
    ">Past / future windows",
    ">Columns: windows of 2h, shifted by 1",
    ">Upper past, lower future",
    ">Projection, SVD → states",
    ">Least squares → A, B, C",
    ">!Unique up to similarity",
  ],
  simPick: [
    "Simulated, base",
    "Pick with the mouse, then Play",
  ],
};
