// Inference: score the published model and log every prediction to `forecasts`.
//
// This is the ONLY place the model runs. The website reads the forecasts table and
// does no inference of its own, so the numbers a visitor sees are literally the same
// rows that get verified later against weather_data. There is no second code path
// to drift out of agreement.
//
// Invoked by pg_cron via pg_net. Features come from the weather_features() SQL
// function -- the same function the training job reads -- so there is no feature
// engineering here to disagree with training.

import { createClient } from "jsr:@supabase/supabase-js@2";
// @ts-ignore -- plain JS module, shared verbatim with the Node parity test
import { assertContract, predictTarget, targetVector } from "../_shared/score.mjs";

const SUPABASE_URL = Deno.env.get("SUPABASE_URL")!;
const SERVICE_ROLE_KEY = Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!;

const ARTIFACT_URL =
  `${SUPABASE_URL}/storage/v1/object/public/models/model-latest.json`;

// The widest rolling window in weather_features is 24h. Asking for less does not
// error -- it silently returns truncated 12h/24h features, i.e. plausible wrong
// numbers. Only the FINAL row of this slice has complete windows.
const WARMUP_HOURS = 25;

// Refuse to forecast from stale readings. If the station has been offline for
// hours, its last reading says nothing useful about the next six, and logging a
// forecast "generated" from old data would quietly poison the accuracy history.
const MAX_FEATURE_AGE_MIN = 30;

// Cached across warm invocations. The artifact is ~1 MB, so re-fetching it on every
// 10-minute tick would be wasteful; a cold start pays for it once.
let cachedArtifact: any = null;

async function loadArtifact() {
  if (cachedArtifact) return cachedArtifact;
  const response = await fetch(ARTIFACT_URL);
  if (!response.ok) {
    throw new Error(
      `could not fetch model artifact (${response.status}); ` +
        `has export.py --upload been run?`,
    );
  }
  cachedArtifact = await response.json();
  return cachedArtifact;
}

Deno.serve(async (req) => {
  const json = (body: unknown, status = 200) =>
    new Response(JSON.stringify(body), {
      status,
      headers: { "Content-Type": "application/json" },
    });

  if (req.method !== "POST") {
    return json({ error: "Method Not Allowed" }, 405);
  }

  try {
    const supabase = createClient(SUPABASE_URL, SERVICE_ROLE_KEY);
    const artifact = await loadArtifact();

    // Fetch the newest feature row. The 25h slice exists only so the rolling
    // windows are complete; ordering descending and taking one row gives the row
    // whose windows are full-depth.
    const since = new Date(Date.now() - WARMUP_HOURS * 3600_000).toISOString();
    const { data: rows, error: featureError } = await supabase
      .rpc("weather_features", { since })
      .order("feature_time", { ascending: false })
      .limit(1);

    if (featureError) throw featureError;
    if (!rows?.length) {
      return json({ skipped: "weather_features returned no rows" });
    }

    const row = rows[0];
    const featureTime = new Date(row.feature_time);
    const ageMin = (Date.now() - featureTime.getTime()) / 60_000;

    if (ageMin > MAX_FEATURE_AGE_MIN) {
      return json({
        skipped: "latest reading is stale",
        feature_time: row.feature_time,
        age_minutes: Math.round(ageMin),
      });
    }

    // Fails loudly if the SQL function no longer returns what the model was fitted
    // on, rather than scoring a misaligned vector and returning confident nonsense.
    assertContract(artifact, row);

    // generated_at is the READING's timestamp, not now(). Two reasons: target
    // instants then land exactly on 5-minute marks so forecast_accuracy can match
    // them to real readings, and the rain window (generated_at, target_time]
    // matches the (t, t+3h] interval the classifier was trained on.
    const generatedAt = featureTime.toISOString();

    // One row per horizon. temp_3h and rain_3h share a target_time, so they belong
    // in the same row -- which is why forecasts is keyed on
    // (generated_at, target_time, model_version) rather than one row per target.
    const byHorizon = new Map<number, Record<string, unknown>>();

    for (const [name, spec] of Object.entries<any>(artifact.targets)) {
      // Each target reads its own subset of the contract, in its own order.
      let value = predictTarget(spec, targetVector(artifact, spec, row));

      // Regression targets predict a CHANGE; add it back to the current reading.
      if (spec.kind === "regression" && spec.add_to_feature) {
        value += row[spec.add_to_feature];
      }

      const horizon = spec.horizon_min;
      if (!byHorizon.has(horizon)) {
        byHorizon.set(horizon, {
          generated_at: generatedAt,
          target_time: new Date(
            featureTime.getTime() + horizon * 60_000,
          ).toISOString(),
          horizon_min: horizon,
          model_version: artifact.version,
        });
      }
      byHorizon.get(horizon)![spec.column ?? name] = value;
    }

    const records = [...byHorizon.values()];

    // Satellite features are NULL when no SatWeave frame is 45 min - 3h old
    // (weather_features). The model handles that -- it was trained with satellite
    // dropout -- but forecasts quietly lose that skill, so make a dead feed loud.
    // Usual causes: satellite-ingest.yml failing, or GitHub disabling scheduled
    // workflows after 60 days without repository activity.
    const satelliteAgeMin =
      row.sat_age_min === null || row.sat_age_min === undefined
        ? null
        : Math.round(row.sat_age_min);
    if (satelliteAgeMin === null) {
      console.warn(
        "satellite feed stale: no SatWeave frame within 3h of " +
          `${row.feature_time}; forecasting without satellite features`,
      );
    }

    // Same for WeatherNext: NULL when no run under 48h old is usable. Runs are
    // usually 7 to 10 h old when first used, so much older means the ingest
    // (weathernext-ingest.yml in weather-station) has stopped.
    const weathernextAgeH =
      row.wn_run_age_h === null || row.wn_run_age_h === undefined
        ? null
        : Math.round(row.wn_run_age_h * 10) / 10;
    if ("wn_run_age_h" in row && (weathernextAgeH === null || weathernextAgeH > 18)) {
      console.warn(
        `weathernext feed stale: run age ${weathernextAgeH ?? "none"} h at ` +
          `${row.feature_time}; temperature forecasts lean on the station alone`,
      );
    }

    // Idempotent: the unique constraint on (generated_at, target_time,
    // model_version) means a retried cron tick, or two ticks landing between
    // readings, cannot double-log the same prediction and skew the metrics.
    const { error: insertError } = await supabase
      .from("forecasts")
      .upsert(records, {
        onConflict: "generated_at,target_time,model_version",
        ignoreDuplicates: true,
      });

    if (insertError) throw insertError;

    return json({
      model_version: artifact.version,
      generated_at: generatedAt,
      feature_age_minutes: Math.round(ageMin * 10) / 10,
      forecasts: records.length,
      horizons_min: records.map((r) => r.horizon_min),
      satellite_age_min: satelliteAgeMin,
      weathernext_run_age_h: weathernextAgeH,
    });
  } catch (err) {
    console.error(err);
    return json({ error: (err as Error)?.message ?? String(err) }, 500);
  }
});
