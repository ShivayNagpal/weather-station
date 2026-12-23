// Scoring for the exported LightGBM artifact.
//
// This is a faithful reimplementation of LightGBM's tree traversal, not an
// approximation. Getting it subtly wrong does not throw -- it produces plausible
// forecasts that quietly disagree with what was validated. parity.test.mjs is what
// proves the two agree, and it should be run on every published artifact.
//
// Imported by both the parity test and the Supabase Edge Function, so serving has
// exactly one scoring implementation.

// LightGBM's kZeroThreshold: values this close to zero count as zero when a
// split's missing_type is "Zero".
const ZERO_THRESHOLD = 1e-35;

// Matches MISSING_TYPES in wx/serialize.py
const MISSING_NONE = 0;
const MISSING_ZERO = 1;
const MISSING_NAN = 2;

/**
 * Walk one tree. Mirrors LightGBM's Tree::NumericalDecision:
 *
 *   if (isnan(v) && missing_type != NaN) v = 0
 *   if ((missing_type == Zero && isZero(v)) || (missing_type == NaN && isnan(v)))
 *       -> default_left ? left : right
 *   else
 *       -> v <= threshold ? left : right
 *
 * The NaN-becomes-zero step is easy to miss and changes the answer whenever a
 * feature is null and the split was learned with missing_type "None".
 */
function scoreTree(root, x) {
  let node = root;
  while (node.v === undefined) {
    let v = x[node.f];

    if (v === null || v === undefined || Number.isNaN(v)) {
      if (node.m !== MISSING_NAN) v = 0;
      else v = NaN;
    }

    const treatAsMissing =
      (node.m === MISSING_ZERO && Math.abs(v) <= ZERO_THRESHOLD) ||
      (node.m === MISSING_NAN && Number.isNaN(v));

    const goLeft = treatAsMissing ? node.dl : v <= node.t;
    node = goLeft ? node.l : node.r;
  }
  return node.v;
}

/** Sum of leaf values across trees. LightGBM folds the intercept into tree 0. */
export function rawScore(model, x) {
  let sum = 0;
  for (const tree of model.trees) sum += scoreTree(tree, x);
  return sum;
}

const logistic = (z) => 1 / (1 + Math.exp(-z));

/**
 * Predict one target.
 *
 * Regression returns the raw sum, which for these models is a temperature DELTA --
 * the caller must add it to the current reading (see `add_to_feature`).
 *
 * Classification applies the same chain sklearn does. The subtlety is what Platt
 * scaling consumes: sklearn requests ["decision_function", "predict_proba"] in that
 * order, and LightGBM 4.x provides decision_function, so the calibrator was fitted
 * on RAW scores. Passing it the logistic-squashed probability instead shifts
 * predictions by tenths of a probability -- silently. Hence `calibration.input`
 * comes from the artifact rather than being assumed here.
 */
export function predictTarget(spec, x) {
  const raw = rawScore(spec.model, x);
  if (spec.kind === 'regression') return raw;

  const cal = spec.calibration;
  if (!cal) return logistic(raw);
  if (cal.type !== 'platt') {
    throw new Error(`unsupported calibration type ${cal.type}`);
  }

  const t = cal.input === 'probability' ? logistic(raw) : raw;
  return 1 / (1 + Math.exp(cal.a * t + cal.b));
}

/**
 * Build the model's input vector from a feature row.
 *
 * Order comes from the artifact's contract, never from Object.keys() -- the model
 * addresses features by position, so a reordering here would map every split onto
 * the wrong variable.
 */
export function featureVector(row, contract) {
  const x = new Array(contract.columns.length);
  for (let i = 0; i < contract.columns.length; i++) {
    const v = row[contract.columns[i]];
    x[i] = v === null || v === undefined ? NaN : v;
  }
  return x;
}

/**
 * The columns one target reads, in its input order. Artifacts from before
 * per-target features fed every target the whole contract.
 */
export function targetColumns(artifact, spec) {
  return spec.features ?? artifact.feature_contract.columns;
}

/** One target's input vector from a feature row. */
export function targetVector(artifact, spec, row) {
  return featureVector(row, { columns: targetColumns(artifact, spec) });
}

/**
 * Verify the feature row the database just returned matches what the model was
 * fitted on. Called before scoring so a changed SQL function fails loudly instead
 * of producing confident nonsense.
 */
export function assertContract(artifact, row) {
  const expected = artifact.feature_contract.columns;
  const missing = expected.filter((c) => !(c in row));
  if (missing.length) {
    throw new Error(
      `feature contract mismatch: model ${artifact.version} expects columns ` +
        `absent from weather_features(): ${missing.join(', ')}`
    );
  }
  const contract = new Set(expected);
  for (const [name, spec] of Object.entries(artifact.targets)) {
    const columns = targetColumns(artifact, spec);
    const outside = columns.filter((c) => !contract.has(c));
    if (outside.length) {
      throw new Error(
        `model ${artifact.version} target ${name} reads columns outside the ` +
          `feature contract: ${outside.join(', ')}`
      );
    }
    if (spec.model.n_features > columns.length) {
      throw new Error(
        `model ${artifact.version} target ${name} splits on feature index ` +
          `${spec.model.n_features - 1} but only has ${columns.length} columns`
      );
    }
  }
}

/** Score every target in the artifact against one feature row. */
export function predictAll(artifact, row) {
  assertContract(artifact, row);

  const out = {};
  for (const [name, spec] of Object.entries(artifact.targets)) {
    const value = predictTarget(spec, targetVector(artifact, spec, row));
    out[name] =
      spec.kind === 'regression' && spec.add_to_feature
        ? value + row[spec.add_to_feature]
        : value;
  }
  return out;
}
