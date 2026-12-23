// Proves the JS scorer reproduces LightGBM's Python predictions exactly.
//
// This is the gate on the serving side, the counterpart to export.py's baseline
// gate. Run it on every artifact before publishing: a divergent tree traversal
// produces plausible forecasts, not errors, so nothing else would catch it.
//
//   node scoring/parity.test.mjs
//
// Fixture and artifact both come from `python export.py`.

import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

// Imports the exact module the Edge Function runs, so parity is proven against
// the deployed scorer rather than a copy of it.
import {
  assertContract,
  predictTarget,
  targetVector,
} from '../supabase/functions/_shared/score.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const ARTIFACTS = join(HERE, '..', 'modelling', 'artifacts');

// Leaf values are serialized as full-precision doubles, so agreement should be at
// float-arithmetic level. A loose tolerance here would defeat the point: the bugs
// this catches (an off-by-one in tree count, a flipped missing-value branch) shift
// predictions by far more than this.
const TOLERANCE = 1e-9;

const artifact = JSON.parse(readFileSync(join(ARTIFACTS, 'model-latest.json')));
const fixture = JSON.parse(readFileSync(join(ARTIFACTS, 'parity_fixture.json')));

console.log(`artifact ${artifact.version}  (${fixture.rows.length} fixture rows)`);

// The fixture's column order must match the artifact's contract, or every feature
// index would address the wrong variable.
const contract = artifact.feature_contract.columns;
if (JSON.stringify(contract) !== JSON.stringify(fixture.columns)) {
  console.error('FAIL: fixture columns do not match the artifact feature contract');
  process.exit(1);
}

// The same checks the Edge Function runs before scoring.
assertContract(artifact, fixture.rows[0]);

let failed = false;

for (const [name, expected] of Object.entries(fixture.expected)) {
  const spec = artifact.targets[name];
  if (!spec) {
    console.error(`FAIL: ${name} is in the fixture but not in the artifact`);
    failed = true;
    continue;
  }

  // Built exactly as the Edge Function builds them: this target's own columns.
  const vectors = fixture.rows.map((row) => targetVector(artifact, spec, row));
  let maxDiff = 0;
  let worstAt = -1;
  for (let i = 0; i < vectors.length; i++) {
    // Compare in the model's native output space -- the raw delta for regression,
    // the calibrated probability for classification. Adding the delta back to the
    // current temperature would mask a scoring bug behind a large offset.
    const diff = Math.abs(predictTarget(spec, vectors[i]) - expected[i]);
    if (diff > maxDiff) {
      maxDiff = diff;
      worstAt = i;
    }
  }

  const ok = maxDiff <= TOLERANCE;
  failed = failed || !ok;
  console.log(
    `  ${ok ? 'pass' : 'FAIL'}  ${name.padEnd(10)} ` +
      `trees=${String(spec.model.trees.length).padStart(4)}  ` +
      `max|diff|=${maxDiff.toExponential(3)}` +
      (ok ? '' : `  (worst row ${worstAt}: js=${predictTarget(spec, vectors[worstAt])} py=${expected[worstAt]})`)
  );
}

if (failed) {
  console.error('\nParity FAILED -- do not publish this artifact.');
  process.exit(1);
}
console.log('\nParity OK: JS scoring matches LightGBM to within tolerance.');
