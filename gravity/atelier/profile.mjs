// Add colour information to native PNG exports. The compressed pixel
// stream is copied as-is and verified before the original is replaced.
import { readFileSync, writeFileSync, renameSync } from 'node:fs';
import { deflateSync, crc32, inflateSync } from 'node:zlib';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
process.chdir(fileURLToPath(new URL('..', import.meta.url)));
const icc = readFileSync('output/work/atelier/Gravity.icc');
assert.equal(icc.toString('ascii', 36, 40), 'acsp');
const chunk = (tag, bytes) => {
  const row = Buffer.alloc(bytes.length + 12);
  row.writeUInt32BE(bytes.length);
  row.write(tag, 4, 4, 'ascii');
  bytes.copy(row, 8);
  row.writeUInt32BE(crc32(row.subarray(4, row.length - 4)), row.length - 4);
  return row;
};
const ints = (...ns) => {
  const b = Buffer.alloc(ns.length * 4);
  ns.forEach((x, i) => b.writeUInt32BE(x, i * 4));
  return b;
};
const profile = Buffer.concat([
  chunk('gAMA', ints(45455)),
  chunk('cHRM', ints(31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000)),
  chunk('iCCP', Buffer.concat([Buffer.from('Gravity RGB\0\0', 'ascii'), deflateSync(icc)])),
]);
function read(buf) {
  assert.equal(buf.subarray(0, 8).toString('hex'), '89504e470d0a1a0a');
  const digest = createHash('sha256');
  const chunks = [];
  let embedded;
  for (let i = 8; i < buf.length; ) {
    const n = buf.readUInt32BE(i),
      type = buf.toString('ascii', i + 4, i + 8),
      next = i + n + 12;
    assert(next <= buf.length);
    assert.equal(crc32(buf.subarray(i + 4, next - 4)), buf.readUInt32BE(next - 4));
    const data = buf.subarray(i + 8, next - 4);
    if (type === 'IDAT') digest.update(data);
    if (type === 'iCCP') embedded = inflateSync(data.subarray(data.indexOf(0) + 2));
    if (!['cHRM', 'gAMA', 'sRGB', 'iCCP'].includes(type)) chunks.push(buf.subarray(i, next));
    if (type === 'IHDR') {
      const dimensions = data.readUInt32BE() + 'x' + data.readUInt32BE(4);
      assert(['3456x2234', '6912x4468'].includes(dimensions), 'Unexpected print size');
      assert.equal(data[8], 16);
      assert.equal(data[9], 2);
    }
    i = next;
  }
  assert(chunks.length > 2);
  return { digest: digest.digest('hex'), embedded, chunks };
}
// Two builds of the same Little CMS profile can have different creation
// times. Compare every field except the 12-byte ICC dateTimeNumber.
const matches = (data) =>
  data?.subarray(0, 24).equals(icc.subarray(0, 24)) && data.subarray(36).equals(icc.subarray(36));
const checkOnly = process.argv[2] === '--check';
const names = process.argv.slice(checkOnly ? 3 : 2);
assert(names.length > 0, 'Provide at least one 16-bit print');
for (const name of names) {
  assert(
    /^output\/(?:exhibition\/prints|work\/atelier|atelier|coda(?:\/prints)?)\/Gravity-(?:41|47)-[A-Za-z]+\.png$/.test(
      name,
    ) ||
      /^output\/(?:work\/folio\/printing|folio\/prints)\/[a-zA-Z0-9]+\/\d{3,}\/[a-z]+\/Gravity-(?:0|[1-9]\d*)-[A-Za-z]+(?:-Wall)?\.png$/.test(
        name,
      ) ||
      /^output\/(?:work\/folio\/transit-prints\/\d{3,}-(?:eclipse|orbit|inscription)-[a-z0-9_]+|transit\/prints\/\d{3,}\/(?:eclipse|orbit|inscription))\/Transit-(?:0|[1-9]\d*)-(?:Eclipse|Orbit|Inscription)(?:-Wall)?\.png$/.test(
        name,
      ) ||
      /^output\/(?:work\/folio\/observatory\/\d{3,}-[A-Za-z]+-[a-z0-9_]+|observatory\/[A-Za-z0-9]+\/prints\/\d{3,}\/[A-Za-z]+)\/Gravity-(?:0|[1-9]\d*)-(?:Eclipse|Slingshot|Horizon|Orbit|Inscription|Syzygy)(?:-Wall)?\.png$/.test(
        name,
      ),
  );
  const original = readFileSync(name),
    src = read(original);
  if (checkOnly) {
    assert(matches(src.embedded), 'Missing or unexpected ICC profile in ' + name);
    continue;
  }
  if (matches(src.embedded)) continue;
  assert(!src.embedded, 'Refusing to overwrite an existing ICC profile');
  const temp = name + '.tagged';
  const [header, ...contents] = src.chunks;
  writeFileSync(temp, Buffer.concat([original.subarray(0, 8), header, profile, ...contents]));
  const after = read(readFileSync(temp));
  assert.equal(src.digest, after.digest);
  assert(after.embedded.equals(icc));
  renameSync(temp, name);
  console.log(name, after.digest);
}

if (checkOnly) console.log(names.length + ' prints checked against the Gravity RGB profile.');
