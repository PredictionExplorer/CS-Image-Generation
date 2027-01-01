// Replay the trait file of a published work with the independently tested
// integrator from cosmic.art. Its two source hashes are pinned in replay.sha256.
import assert from 'node:assert/strict';
import { readFileSync, mkdirSync, writeFileSync, renameSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { resolve } from 'node:path';
import {
  chosenBeginning,
  shiftToCentreOfMass,
  energyAndMomentum,
  integrator,
  measureWindow,
  compare,
} from './.tools/replay/orbit.ts';
import { principalPlane } from './.tools/replay/plane.ts';

const scratch = resolve('output/work');
mkdirSync(scratch, { recursive: true });
function count(n, lo, hi) {
  assert(Number.isSafeInteger(n) && n >= lo && n <= hi, 'Invalid recording length or index');
  return n;
}
function prepare(id, seed) {
  count(id, 0, 99999999);
  assert.match(seed, /^0x[0-9a-f]{64}$/);
  const source = readFileSync(resolve(scratch, 'records', id + '.json'));
  assert(source.length > 0 && source.length < 262144);
  const traitsSha256 = createHash('sha256').update(source).digest('hex');
  const traits = JSON.parse(source);
  assert.equal(traits.seed.toLowerCase(), seed);
  assert.match(traits.schema_version, /^1[.]/);
  const sim = traits.simulation,
    borda = traits.generation.borda;
  assert.equal(sim.integrator, 'yoshida4');
  const retryCount = count(borda.retry_count, 0, 16);
  const candidatesPerAttempt = count(borda.total_candidates / (1 + retryCount), 1, 1_000_000);
  assert.equal(typeof borda.weights_randomized, 'boolean');
  const steps = count(sim.steps, 1_000_000, 1_000_000);
  const warmupSteps = count(sim.warmup_steps, 0, 10_000_000);
  const dt = sim.dt;
  assert.equal(dt, 0.001);
  const g = {
    steps,
    warmupSteps,
    candidatesPerAttempt,
    selectedIndex: count(borda.selected_index, 0, candidatesPerAttempt - 1),
    retryCount,
    weightsRandomized: borda.weights_randomized,
  };
  const published = {
    masses: sim.masses,
    totalEnergy: sim.total_energy,
    angularMomentum: sim.angular_momentum,
    closestApproach: sim.closest_approach,
    syzygyCount: sim.syzygy_count,
    braid: sim.braid,
  };
  assert(
    published.masses.length === 3 && published.masses.every((m) => Number.isFinite(m) && m > 0),
  );
  const { bodies, attempt } = chosenBeginning({ ...g, seed, dt, masses: published.masses });
  shiftToCentreOfMass(bodies);
  const { masses, positions, velocities } = bodies;
  const { energy, angularMomentum } = energyAndMomentum(bodies);
  const step = integrator(masses, positions, velocities, dt);
  // The first frame has a real history. Keep the last 4 s of warmup solely for tails.
  const pre = Math.min(warmupSteps, Math.ceil((steps * 4) / 30));
  const before = new Float64Array(9 * pre);
  for (let i = 0; i < warmupSteps; i++) {
    if (i >= warmupSteps - pre) before.set(positions, 9 * (i - warmupSteps + pre));
    step();
  }
  const measured = measureWindow(masses, dt, steps, { positions, velocities }, { stride: 100 });
  const checks = compare(published, { ...measured, masses, totalEnergy: energy, angularMomentum });
  assert.equal(checks.length, 10);
  for (const check of checks) assert(check.exact, JSON.stringify(check));

  const { axes, bounds, mean } = principalPlane(measured.samples.positions, measured.samples.count);
  const [a, b] = axes;
  const n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const span = Math.max(bounds.u1 - bounds.u0, bounds.v1 - bounds.v0);
  const scale = 2 / span;
  const totalMass = masses.reduce((a, b) => a + b);
  const data = new Float32Array((steps + pre) * 12);
  // Store every integration step. A fast encounter can turn entirely between video frames.
  function put(frame, P, offset) {
    for (let k = 0; k < 3; k++) {
      const j = offset + k * 3,
        o = frame * 12 + k * 4;
      const x = P[j] - mean[0],
        y = P[j + 1] - mean[1],
        z = P[j + 2] - mean[2];
      data[o] = scale * (x * a[0] + y * a[1] + z * a[2] - (bounds.u0 + bounds.u1) / 2);
      data[o + 1] = scale * (x * b[0] + y * b[1] + z * b[2] - (bounds.v0 + bounds.v1) / 2);
      data[o + 2] = scale * (x * n[0] + y * n[1] + z * n[2]);
      data[o + 3] = (masses[k] * 3) / totalMass;
    }
  }
  for (let i = 0; i < pre; i++) put(i, before, 9 * i);
  for (let i = 0; i < steps; i++) {
    put(pre + i, positions, 0);
    step();
  }
  assert(data.every(Number.isFinite));
  const sha256 = createHash('sha256').update(data).digest('hex');
  const info = {
    id,
    seed,
    traitsSha256,
    attempt,
    masses,
    steps,
    pre,
    dt,
    scale,
    axes,
    bounds,
    closest: measured.closestApproach,
    alignments: measured.syzygies,
    checks,
    sha256,
  };
  // Repeated deterministic exports can share a recording. A reader
  // must never see a partially written motion buffer or JSON file.
  const publish = (extension, bytes) => {
    const path = resolve(scratch, id + extension);
    const working = path + '.' + process.pid + '.part';
    writeFileSync(working, bytes);
    renameSync(working, path);
  };
  publish('.f32', data);
  publish('.json', JSON.stringify(info, null, 2) + '\n');
  console.log('#' + id, checks.length + ' exact checks, closest', info.closest, 'data', sha256);
}
assert.equal(process.argv.length, 4);
prepare(Number(process.argv[2]), process.argv[3]);
