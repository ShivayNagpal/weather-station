-- Forecast log: one row per (inference run, predicted instant).
--
-- Every prediction the model makes is recorded here at the moment it is made.
-- This table is both what the website displays AND what gets verified later
-- against weather_data, so there is exactly one inference path and the numbers
-- shown to visitors are the same numbers the accuracy metrics are computed from.
--
-- Note the two distinct timestamps:
--   generated_at -- when inference ran (what the model could possibly know)
--   target_time  -- the instant being predicted
-- Keeping both is what makes honest verification possible; horizon_min is
-- derived from them and stored so charts can filter to a single horizon
-- (mixing +1h and +6h predictions makes any error metric meaningless).

create table if not exists public.forecasts (
  id            bigserial primary key,

  generated_at  timestamptz not null,
  target_time   timestamptz not null,
  horizon_min   integer     not null,
  model_version text        not null,

  -- Predicted temperature AT target_time.
  temperature   double precision,

  -- Probability of any rain in the interval (generated_at, target_time].
  -- Note this is a *window* prediction while temperature is a *point*
  -- prediction; forecast_accuracy verifies each accordingly.
  rain_prob     double precision,

  -- Predicted PM2.5 AT target_time.
  pm_25         double precision,

  created_at    timestamptz not null default now(),

  constraint forecasts_horizon_positive
    check (horizon_min > 0),

  constraint forecasts_target_after_generated
    check (target_time > generated_at),

  constraint forecasts_rain_prob_range
    check (rain_prob is null or (rain_prob >= 0 and rain_prob <= 1)),

  -- Re-running inference for the same instant with the same model is a no-op
  -- rather than a duplicate, so a retried cron tick cannot skew the metrics.
  constraint forecasts_unique_prediction
    unique (generated_at, target_time, model_version)
);

-- Serving the current forecast: newest run, ordered by horizon.
create index if not exists forecasts_generated_at_idx
  on public.forecasts (generated_at desc, horizon_min);

-- Verification join against weather_data.
create index if not exists forecasts_target_time_idx
  on public.forecasts (target_time);

-- Comparing live error across model versions (i.e. did retraining help?).
create index if not exists forecasts_model_version_idx
  on public.forecasts (model_version, horizon_min);

-- The website reads this with the anon key; only the service role (used by the
-- Edge Function) may write, since no insert/update/delete policy is defined.
alter table public.forecasts enable row level security;

drop policy if exists "forecasts are publicly readable" on public.forecasts;
create policy "forecasts are publicly readable"
  on public.forecasts
  for select
  to anon, authenticated
  using (true);
