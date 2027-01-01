// Normalize mu to the same coordinates as the cached orbit. X=s*x
// requires X''=-G*m*s^3*X/|X|^3. The integration clock stays in source units.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import {
  readFileSync,
  writeFileSync,
  existsSync,
  renameSync,
  createReadStream,
  statSync,
} from 'node:fs';
import { fileURLToPath } from 'node:url';

process.chdir(fileURLToPath(new URL('..', import.meta.url)));
import { G } from '../.tools/replay/orbit.ts';
const sha = (file) => createHash('sha256').update(readFileSync(file)).digest('hex');
async function cacheDigest(path) {
  const hash = createHash('sha256');
  for await (const part of createReadStream(path)) hash.update(part);
  return hash.digest('hex');
}
const dir = 'output/work/atelier/';
const binary = dir + 'particles';
assert(process.argv.length > 2);
const ids = process.argv.slice(2).map(Number);
for (const id of ids) {
  assert(Number.isSafeInteger(id) && id >= 0 && id < 100000000);
  const input = 'output/work/' + id;
  const record = JSON.parse(readFileSync(input + '.json', 'utf8'));
  assert.equal(record.id, id);
  assert.equal(record.sha256, sha(input + '.f32'));
  assert.equal(record.steps, 1e6);
  assert.equal(record.dt, 0.001);
  assert.equal(record.checks.length, 10);
  assert(record.checks.every((check) => check.exact));
  const mu = record.masses.map((m) => G * m * record.scale ** 3);
  const reference = JSON.stringify({
    mu,
    G,
    dt: record.dt,
    pre: record.pre,
    sha256: record.sha256,
    sources: ['atelier/Particles.cpp', 'atelier/Dust.h', 'MovingFrame.h'].map(sha),
  });
  const base = dir + id + '-dust';
  if (existsSync(base + '.f32') && existsSync(base + '.json')) {
    const meta = JSON.parse(readFileSync(base + '.json', 'utf8'));
    if (
      JSON.stringify(meta.inputs) === reference &&
      meta.bytes === statSync(base + '.f32').size &&
      meta.sha256 === (await cacheDigest(base + '.f32'))
    ) {
      console.log('Reusing verified tracer data for #' + id);
      continue;
    }
  }
  const stdout = execFileSync(binary, [id, record.pre, record.dt, ...mu].map(String), {
    encoding: 'utf8',
  });
  const summary = JSON.parse(stdout);
  assert.equal(summary.id, id);
  assert(
    summary.maxPlaneError < 2e-5 && summary.minActive > 0 && summary.maxActive <= summary.particles,
  );
  const bytes = statSync(base + '.part').size;
  assert.equal(bytes, 16 * (3 * record.steps + summary.samples * summary.particles));
  writeFileSync(
    base + '.json.part',
    JSON.stringify(
      {
        inputs: JSON.parse(reference),
        ...summary,
        bytes,
        sha256: await cacheDigest(base + '.part'),
      },
      null,
      2,
    ) + '\n',
  );
  renameSync(base + '.part', base + '.f32');
  renameSync(base + '.json.part', base + '.json');
  console.log(stdout);
}
