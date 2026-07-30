-- Schedule inference every 10 minutes.
--
-- Why 10 minutes and not faster: readings arrive every 5 minutes, and a +1h..+6h
-- forecast barely moves between consecutive readings. Every tick that lands
-- between readings is a no-op anyway -- the forecasts table is keyed on
-- (generated_at, target_time, model_version) where generated_at is the READING's
-- timestamp, so a duplicate tick upserts onto the same row instead of double-logging.
--
-- Why not GitHub Actions: Actions delays scheduled runs by 5-15+ minutes, silently
-- disables workflows after 60 days without a commit, and floors at 5 minutes.
-- pg_cron has none of those properties.
--
-- The service-role key is read from Vault at run time rather than embedded here, so
-- this migration is safe to commit. cron.job stores this SQL text verbatim -- an
-- inline key would be readable by anyone who can select from cron.job.

do $$
begin
  if exists (select 1 from cron.job where jobname = 'predict-weather') then
    perform cron.unschedule('predict-weather');
  end if;
end $$;

select cron.schedule(
  'predict-weather',
  '*/10 * * * *',
  $job$
  select net.http_post(
    url := 'https://opdmffvwhlvdjgsnkgby.supabase.co/functions/v1/predict-weather',
    headers := jsonb_build_object(
      'Content-Type', 'application/json',
      'Authorization', 'Bearer ' || (
        select decrypted_secret
        from vault.decrypted_secrets
        where name = 'service_role_key'
      )
    ),
    body := '{}'::jsonb,
    -- Generous: a cold start has to fetch the ~1 MB model artifact from Storage.
    timeout_milliseconds := 25000
  );
  $job$
);
