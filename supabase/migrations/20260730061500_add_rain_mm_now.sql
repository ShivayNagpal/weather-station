-- Add rain_mm_now: this single reading's rainfall, in mm.
--
-- Two reasons:
--   1. It is the finest-grained rain feature available (the next narrowest is a
--      10-minute window), and short-lag rain is strongly autocorrelated.
--   2. It makes the rain label exactly right. The label is "any rain in
--      (t, t+3h]", and the view can only give closed windows: rain_mm_3h at
--      time t+3h covers [t, t+3h], which INCLUDES the current instant. Without
--      rain_mm_now there is no way to subtract it out, so the label would be
--      trivially 1 whenever it is already raining -- inflating apparent skill.
--      With it:  rain_in(t, t+3h] = rain_mm_3h(t+3h) - rain_mm_now(t)
--
-- Appended to the end of the returned columns so existing positional
-- assumptions elsewhere do not shift.

-- Adding an OUT column changes the return type, which CREATE OR REPLACE
-- rejects. Dropping also drops the function's grants, so they are re-issued.
drop function if exists public.weather_features(timestamptz);


-- Derived features for every reading at or after `since`.
--
-- IMPORTANT -- truncated windows at the start of the slice:
-- Rows near `since` do not have a full window of history behind them, so e.g.
-- rain_mm_24h on the first row is not really a 24h total. Callers must discard
-- the leading rows.
--
-- The widest window here is 24h, so inference must request AT LEAST 25 hours and
-- use ONLY the final row. Requesting less does not error -- it silently returns
-- truncated 12h/24h features, i.e. plausible wrong numbers. Training asks for all
-- history and drops the first day.
--
-- All windows are RANGE-based (time), never ROWS-based (position). At 5-minute
-- cadence "1h ago" looks like LAG(x, 12), but ~14% of readings are missing, so a
-- positional lag would silently reach back to an arbitrary earlier timestamp and
-- call it an hour ago. RANGE degrades honestly across gaps instead.
create or replace function public.weather_features(since timestamptz)
returns table (
  feature_time        timestamptz,

  -- current conditions
  temperature         double precision,
  humidity            double precision,
  pressure            double precision,
  pm_25               double precision,
  pm_10               double precision,
  dewpoint            double precision,
  dewpoint_depression double precision,

  -- temperature history
  temp_1h_ago         double precision,
  temp_3h_ago         double precision,
  temp_24h_ago        double precision,
  temp_delta_1h       double precision,
  temp_delta_3h       double precision,
  temp_mean_1h        double precision,
  temp_min_24h        double precision,
  temp_max_24h        double precision,

  -- pressure: tendency is the strongest rain signal a single station has,
  -- and variability (std) indicates instability independently of direction
  pressure_delta_1h   double precision,
  pressure_delta_3h   double precision,
  pressure_delta_6h   double precision,
  pressure_delta_12h  double precision,
  pressure_delta_24h  double precision,
  pressure_std_3h     double precision,
  pressure_std_6h     double precision,

  -- humidity
  humidity_mean_1h    double precision,
  humidity_mean_3h    double precision,
  humidity_mean_6h    double precision,
  humidity_delta_1h   double precision,
  humidity_delta_3h   double precision,

  -- rain, tips converted to mm. Multiple windows because they encode different
  -- physics: 10m/30m = is it raining now (short-lag rain is highly
  -- autocorrelated), 1h/3h = current cell intensity, 6h/24h = how wet the
  -- airmass and ground already are.
  rain_mm_10m         double precision,
  rain_mm_30m         double precision,
  rain_mm_1h          double precision,
  rain_mm_3h          double precision,
  rain_mm_6h          double precision,
  rain_mm_24h         double precision,

  -- particulates (rain scavenges them, so they carry some signal)
  pm_25_mean_1h       double precision,
  pm_25_mean_6h       double precision,
  pm_10_mean_1h       double precision,

  -- cyclical time encodings
  tod_sin             double precision,
  tod_cos             double precision,
  doy_sin             double precision,
  doy_cos             double precision,

  -- how many readings actually landed in the trailing 6h. With ~86% uptime the
  -- model benefits from being able to see when a window is sparse.
  obs_count_6h        integer,

  -- this single reading's rainfall
  rain_mm_now         double precision
)
language sql
stable
parallel safe
as $$
  select
    wd.time,

    wd.temperature::double precision,
    wd.humidity::double precision,
    wd.pressure::double precision,
    wd.pm_25::double precision,
    wd.pm_10::double precision,
    public.dew_point(wd.temperature::double precision, wd.humidity::double precision),
    wd.temperature::double precision
      - public.dew_point(wd.temperature::double precision, wd.humidity::double precision),

    first_value(wd.temperature::double precision) over w1h,
    first_value(wd.temperature::double precision) over w3h,
    first_value(wd.temperature::double precision) over w24h,
    wd.temperature::double precision - first_value(wd.temperature::double precision) over w1h,
    wd.temperature::double precision - first_value(wd.temperature::double precision) over w3h,
    avg(wd.temperature::double precision) over w1h,
    min(wd.temperature::double precision) over w24h,
    max(wd.temperature::double precision) over w24h,

    wd.pressure::double precision - first_value(wd.pressure::double precision) over w1h,
    wd.pressure::double precision - first_value(wd.pressure::double precision) over w3h,
    wd.pressure::double precision - first_value(wd.pressure::double precision) over w6h,
    wd.pressure::double precision - first_value(wd.pressure::double precision) over w12h,
    wd.pressure::double precision - first_value(wd.pressure::double precision) over w24h,
    stddev_samp(wd.pressure::double precision) over w3h,
    stddev_samp(wd.pressure::double precision) over w6h,

    avg(wd.humidity::double precision) over w1h,
    avg(wd.humidity::double precision) over w3h,
    avg(wd.humidity::double precision) over w6h,
    wd.humidity::double precision - first_value(wd.humidity::double precision) over w1h,
    wd.humidity::double precision - first_value(wd.humidity::double precision) over w3h,

    coalesce(sum(wd.rain_tips) over w10m, 0)::double precision * 1.395,
    coalesce(sum(wd.rain_tips) over w30m, 0)::double precision * 1.395,
    coalesce(sum(wd.rain_tips) over w1h,  0)::double precision * 1.395,
    coalesce(sum(wd.rain_tips) over w3h,  0)::double precision * 1.395,
    coalesce(sum(wd.rain_tips) over w6h,  0)::double precision * 1.395,
    coalesce(sum(wd.rain_tips) over w24h, 0)::double precision * 1.395,

    avg(wd.pm_25::double precision) over w1h,
    avg(wd.pm_25::double precision) over w6h,
    avg(wd.pm_10::double precision) over w1h,

    -- extract() on a timestamptz depends on the session TimeZone, which would
    -- make these features differ between the Python training job and the Deno
    -- Edge Function. Pinning to UTC makes them deterministic. (It also recovers
    -- the wall-clock the firmware actually wrote -- see the timestamp note in
    -- firmware_v4.ino, which labels IST as 'Z'.)
    sin(2 * pi() * (extract(hour   from wd.time at time zone 'UTC')::double precision
                  + extract(minute from wd.time at time zone 'UTC')::double precision / 60.0) / 24.0),
    cos(2 * pi() * (extract(hour   from wd.time at time zone 'UTC')::double precision
                  + extract(minute from wd.time at time zone 'UTC')::double precision / 60.0) / 24.0),
    sin(2 * pi() * extract(doy from wd.time at time zone 'UTC')::double precision / 365.25),
    cos(2 * pi() * extract(doy from wd.time at time zone 'UTC')::double precision / 365.25),

    (count(*) over w6h)::integer,

    coalesce(wd.rain_tips, 0)::double precision * 1.395

  from public.weather_data wd
  where wd.time >= since
  window
    w10m as (order by wd.time range between interval '10 minutes' preceding and current row),
    w30m as (order by wd.time range between interval '30 minutes' preceding and current row),
    w1h  as (order by wd.time range between interval '1 hour'     preceding and current row),
    w3h  as (order by wd.time range between interval '3 hours'    preceding and current row),
    w6h  as (order by wd.time range between interval '6 hours'    preceding and current row),
    w12h as (order by wd.time range between interval '12 hours'   preceding and current row),
    w24h as (order by wd.time range between interval '24 hours'   preceding and current row)
  order by wd.time;
$$;

comment on function public.weather_features is
  'Derived model features per reading, from `since` onward. Single source of truth shared by training and inference. Leading rows have truncated windows and must be discarded by the caller.';

grant execute on function public.weather_features(timestamptz) to anon, authenticated, service_role;
grant execute on function public.dew_point(double precision, double precision) to anon, authenticated, service_role;
