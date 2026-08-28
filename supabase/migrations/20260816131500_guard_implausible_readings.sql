-- Keep physically impossible values out of the reported accuracy metrics.
--
-- Found in production: a single BME280 read glitch stored 183.12 degC at
-- 2026-07-31T06:35 (with entirely plausible humidity and pressure alongside it, so
-- nothing else flagged it). The model then consumed that reading as a feature and
-- emitted four forecasts near 182 degC. Two of those later verified against real
-- observations, which inflated the all-time +1h MAE from 1.005 to 1.146: a 14%
-- overstatement of the model's error caused by two rows out of 2,231.
--
-- The bound is deliberately wide. Nainital at 2,084 m runs roughly -10 to 35 degC,
-- so -30 to 50 catches sensor garbage without ever excluding real weather. A row is
-- only dropped from the metrics when the prediction or the observation is outside
-- physical possibility, never because the model was merely very wrong.
--
-- NOTE this treats the symptom. The cause is that log-weather validates `time` and
-- checks the numeric fields are numbers, but never bounds them, so an impossible
-- temperature is accepted and stored. Adding a range check at ingest would stop the
-- value reaching weather_data, the feature view, and the model in the first place.
-- Not done here because that is the live ingest path for a remote station.
--
-- forecast_skill also now reports implausible_n rather than silently discarding, so
-- a filtered row is always visible as a count somewhere.

create or replace view public.forecast_accuracy
with (security_invoker = true) as
select
  f.id,
  f.generated_at,
  f.target_time,
  f.horizon_min,
  f.model_version,

  f.temperature                                        as predicted_temperature,
  pt.temperature::double precision                     as actual_temperature,
  f.temperature - pt.temperature::double precision      as temperature_error,
  abs(f.temperature - pt.temperature::double precision) as temperature_abs_error,

  f.pm_25                                    as predicted_pm_25,
  pt.pm_25::double precision                 as actual_pm_25,
  f.pm_25 - pt.pm_25::double precision       as pm_25_error,

  f.rain_prob as predicted_rain_prob,
  case when win.obs = 0 then null else win.tips > 0 end as actual_rain,

  case
    when win.obs = 0 or f.rain_prob is null then null
    else power(f.rain_prob - (case when win.tips > 0 then 1.0 else 0.0 end), 2)
  end as rain_brier,

  win.obs as window_obs_count,
  pt.time as matched_reading_time,

  -- Appended, so CREATE OR REPLACE accepts it. True when both sides of the
  -- comparison are physically possible temperatures.
  (
    (f.temperature is null or f.temperature between -30 and 50)
    and (pt.temperature is null or pt.temperature::double precision between -30 and 50)
  ) as plausible

from public.forecasts f

left join lateral (
  select w.time, w.temperature, w.pm_25
  from public.weather_data w
  where w.time between f.target_time - interval '5 minutes'
                   and f.target_time + interval '5 minutes'
  order by abs(extract(epoch from (w.time - f.target_time)))
  limit 1
) pt on true

left join lateral (
  select coalesce(sum(w.rain_tips), 0) as tips,
         count(*)                      as obs
  from public.weather_data w
  where w.time >  f.generated_at
    and w.time <= f.target_time
) win on true;

comment on view public.forecast_accuracy is
  'Logged forecasts joined to observed reality. Point targets matched to nearest reading; rain verified across the whole forecast window. Filter to a single horizon_min before aggregating. The `plausible` flag is false where a sensor glitch put either side outside -30..50 degC.';


create or replace view public.forecast_skill
with (security_invoker = true) as
select
  model_version,
  horizon_min,
  count(*) filter (where actual_temperature is not null and plausible) as temperature_n,
  avg(temperature_abs_error) filter (where plausible)                  as temperature_mae,
  stddev_samp(temperature_error) filter (where plausible)              as temperature_error_sd,
  avg(temperature_error) filter (where plausible)                      as temperature_bias,
  count(*) filter (where actual_rain is not null)                      as rain_n,
  avg(rain_brier)                                                      as rain_brier_score,
  avg(case when actual_rain then 1.0 else 0.0 end)                     as rain_base_rate,
  min(generated_at)                                                    as first_forecast,
  max(generated_at)                                                    as last_forecast,
  -- Never drop rows silently: a filtered forecast still shows up here.
  count(*) filter (where actual_temperature is not null and not plausible) as implausible_n
from public.forecast_accuracy
group by model_version, horizon_min;

comment on view public.forecast_skill is
  'Aggregate skill per model version and horizon, excluding rows where a sensor glitch made the comparison meaningless (counted in implausible_n). Compare temperature_mae against a persistence baseline and rain_brier_score against the base rate; neither number means anything on its own.';

grant select on public.forecast_accuracy to anon, authenticated;
grant select on public.forecast_skill to anon, authenticated;
