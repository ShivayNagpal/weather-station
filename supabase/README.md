# Supabase

This directory holds the **Edge Functions** (`log-weather`, `predict-weather`)
and their shared scorer. Deploy from here:

    supabase functions deploy predict-weather

**Database migrations live in the portfolio repo**, `portfolio/supabase/migrations/`.
The project (`opdmffvwhlvdjgsnkgby`) is shared with the portfolio site, so that
directory is the single, complete migration history. Run `supabase db push`
from there, never from here. The weather objects (`weather_data`,
`weather_features()`, `forecasts`, `forecast_accuracy`, `satellite_frames`)
are defined there too.
