-- Verification: every logged forecast joined against what actually happened.
--
-- Truth already lives in weather_data, so nothing needs backfilling -- reality is
-- joined on at read time.
--
-- Temperature and PM2.5 are POINT predictions (value at target_time), so they are
-- matched to the nearest reading. Rain is a WINDOW prediction (any rain between
-- generated_at and target_time), so it is verified by aggregating over that whole
-- interval. Verifying rain at a single instant would be wrong and would make the
-- model look far worse than it is.
--
-- LEFT JOINs keep unverified forecasts visible rather than silently dropping
-- them, so you can tell "the model was wrong" apart from "the station was down".
-- Filter on `actual_temperature is not null` for accuracy work.
--
-- When charting, ALWAYS filter to a single horizon_min. Averaging +1h and +6h
-- predictions together produces a number that means nothing.

create or replace view public.forecast_accuracy
with (security_invoker = true) as
select
  f.id,
  f.generated_at,
  f.target_time,
  f.horizon_min,
  f.model_version,

  -- point predictions
  f.temperature                                        as predicted_temperature,
  pt.temperature::double precision                     as actual_temperature,
  f.temperature - pt.temperature::double precision      as temperature_error,
  abs(f.temperature - pt.temperature::double precision) as temperature_abs_error,

  f.pm_25                                    as predicted_pm_25,
  pt.pm_25::double precision                 as actual_pm_25,
  f.pm_25 - pt.pm_25::double precision       as pm_25_error,

  -- window prediction: did any rain fall in (generated_at, target_time]?
  f.rain_prob as predicted_rain_prob,
  case when win.obs = 0 then null else win.tips > 0 end as actual_rain,

  -- per-row Brier score; average it to get the calibration metric. Null when the
  -- station recorded nothing in the window, since absence of data is not absence
  -- of rain.
  case
    when win.obs = 0 or f.rain_prob is null then null
    else power(f.rain_prob - (case when win.tips > 0 then 1.0 else 0.0 end), 2)
  end as rain_brier,

  -- coverage diagnostics
  win.obs as window_obs_count,
  pt.time as matched_reading_time

from public.forecasts f

-- nearest actual reading to target_time, within +/-5 min (one sensor interval)
left join lateral (
  select w.time, w.temperature, w.pm_25
  from public.weather_data w
  where w.time between f.target_time - interval '5 minutes'
                   and f.target_time + interval '5 minutes'
  order by abs(extract(epoch from (w.time - f.target_time)))
  limit 1
) pt on true

-- everything the station recorded across the forecast window
left join lateral (
  select coalesce(sum(w.rain_tips), 0) as tips,
         count(*)                      as obs
  from public.weather_data w
  where w.time >  f.generated_at
    and w.time <= f.target_time
) win on true;

comment on view public.forecast_accuracy is
  'Logged forecasts joined to observed reality. Point targets matched to nearest reading; rain verified across the whole forecast window. Filter to a single horizon_min before aggregating.';

grant select on public.forecast_accuracy to anon, authenticated;


-- Pre-aggregated skill scores, so the website reads one small row per
-- (model_version, horizon) instead of pulling thousands of rows to average
-- them client-side. Also the empirical answer to "did retraining help?".
create or replace view public.forecast_skill
with (security_invoker = true) as
select
  model_version,
  horizon_min,
  count(*) filter (where actual_temperature is not null) as temperature_n,
  avg(temperature_abs_error)                             as temperature_mae,
  stddev_samp(temperature_error)                         as temperature_error_sd,
  avg(temperature_error)                                 as temperature_bias,
  count(*) filter (where actual_rain is not null)        as rain_n,
  avg(rain_brier)                                        as rain_brier_score,
  avg(case when actual_rain then 1.0 else 0.0 end)       as rain_base_rate,
  min(generated_at)                                      as first_forecast,
  max(generated_at)                                      as last_forecast
from public.forecast_accuracy
group by model_version, horizon_min;

comment on view public.forecast_skill is
  'Aggregate skill per model version and horizon. Compare temperature_mae against a persistence baseline and rain_brier_score against the base rate; neither number means anything on its own.';

grant select on public.forecast_skill to anon, authenticated;
