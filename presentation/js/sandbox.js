// Double-integrator simulation (specs.md §6) for the scripted runs of actors/sim.js: a seeded
// noise generator and the noisy loop on base inflation, where the lifted loop equals the plain one.

export function rng(seed) {
  let a = seed >>> 0;
  const uniform = () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare = null;
  const normal = () => {
    if (spare !== null) { const s = spare; spare = null; return s; }
    let u = 0; while (u === 0) u = uniform();
    const v = uniform();
    const r = Math.sqrt(-2 * Math.log(u));
    spare = r * Math.sin(2 * Math.PI * v);
    return r * Math.cos(2 * Math.PI * v);
  };
  return { uniform, normal };
}

/** Simulate T steps of the noisy loop for gain K, using pre-drawn noise. */
export function simulate(c, K, x0, noise, channel, sigma) {
  const { h, T } = c;
  let p = x0[0], v = x0[1];
  const pos = new Float64Array(T), cost = new Float64Array(T), ctrl = new Float64Array(T);
  let J = 0;
  for (let k = 0; k < T; k++) {
    // What the controller observes
    let yp = p, yv = v;
    if (channel === "measurement") { yp += sigma * noise.m[2 * k]; yv += sigma * noise.m[2 * k + 1]; }
    let u = -(K[0] * yp + K[1] * yv);
    if (channel === "control") u *= 1 + sigma * noise.c[k];
    J += p * p + v * v + u * u;  // Q̃ before the noise on the state, R̃ after the control noise
    pos[k] = p; cost[k] = J; ctrl[k] = u;
    let a11 = 1, a12 = h, a21 = 0, a22 = 1, b1 = h * h / 2, b2 = h;
    if (channel === "parametric") {
      const o = 6 * k;
      a11 += sigma * noise.p[o]; a12 += sigma * noise.p[o + 1]; a21 += sigma * noise.p[o + 2];
      a22 += sigma * noise.p[o + 3]; b1 += sigma * noise.p[o + 4]; b2 += sigma * noise.p[o + 5];
    }
    const pn = a11 * p + a12 * v + b1 * u;
    const vn = a21 * p + a22 * v + b2 * u;
    p = pn; v = vn;
    if (channel === "disturbance") p += sigma * Math.sin(0.01 * k);
    if (!Number.isFinite(p) || Math.abs(p) > 1e9) {
      for (let j = k + 1; j < T; j++) { pos[j] = NaN; cost[j] = Infinity; }
      return { pos, cost, ctrl, J: Infinity };
    }
  }
  return { pos, cost, ctrl, J };
}
