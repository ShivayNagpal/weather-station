-- Extensions for scheduled inference.
--
-- pg_cron runs the schedule inside Postgres, and pg_net makes the outbound HTTP
-- call to the Edge Function. Doing it here rather than in GitHub Actions buys
-- three things: no queue jitter (Actions delays scheduled runs 5-15+ minutes),
-- no 60-day auto-disable when the repo goes quiet, and genuine minute-level
-- granularity instead of approximate.
create extension if not exists pg_cron;
create extension if not exists pg_net;
