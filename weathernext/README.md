# WeatherNext 3 at the roof

Google DeepMind's WeatherNext 3 forecasts, read at the station's grid point and
fed to the forecast models as extra features. The roof stays the truth: every
target and score is the station's own reading, and WeatherNext is one more input.

| File | What it does |
|---|---|
| `probe.py` | Stage 1, read-only: variables, coverage, release delay, comparison with the roof |
| `backfill.py` | Stage 2: every run since 2025-10-26 to `data/` (git-ignored) |
| `backtest.py` | Stage 3: station model vs station + WeatherNext, live period held out |
| `importance.py` | Which feature groups earn their place (grouped permutation importance) |
| `wnstore.py` | The `weathernext_runs` table: row format, availability rule, upsert |
| `load.py` | Upserts the local backfill into `weathernext_runs` |
| `sync.py` | Live ingest, every 15 minutes (`.github/workflows/weathernext-ingest.yml`) |

Features are computed in SQL, in `weather_features()` (portfolio repo,
`supabase/migrations/20261222000000_weathernext_features.sql`), so training and
the Edge Function share one definition. The SQL matches `backtest.py`'s Python
features to within float32 rounding on every column.

## When a run may be used

A run Earth Engine received within 24 h of its init time was released live, and
is usable 45 minutes after it arrived. Older history was backfilled by Google
months later, so it is usable at init + 8.5 h (95th percentile of live delays)
plus 45 minutes. `wnstore.availability` is the one definition; `backtest.py` and
the table both use it.

## Licence

© 2024-6 Google LLC, whose machine learning models were used to create the
experimental data made available under the following licence terms
https://storage.googleapis.com/weathernext-public/terms-of-use.pdf. This data is
intended for experimental modelling only and is not intended, validated, or
approved for real world use.

Data less than an hour old may not be republished, and this repository and its
Actions logs are public. So:

- `weathernext_runs` and `weather_features()` are service-role only.
- Nothing here prints a forecast value, and `data/` is git-ignored.
- The retrain no longer uploads `parity_fixture.json` as an Actions artifact.

## Setup for the live ingest

The ingest runs as your own Google account, which is already approved for
WeatherNext. Make a separate login for it, so it can be revoked on its own:

1. Create the login in a throwaway gcloud config (your normal login is untouched):

       export CLOUDSDK_CONFIG="$(mktemp -d)"
       gcloud auth application-default login \
         --scopes=https://www.googleapis.com/auth/earthengine,https://www.googleapis.com/auth/cloud-platform

   gcloud insists on the `cloud-platform` scope, so this login can do whatever
   your account can do in Google Cloud. Treat it like a password.
2. Test it: `GOOGLE_APPLICATION_CREDENTIALS="$CLOUDSDK_CONFIG/application_default_credentials.json" python sync.py --check`
3. Save it as the repository secret `GCP_USER_CREDENTIALS`:
   `gh secret set GCP_USER_CREDENTIALS < "$CLOUDSDK_CONFIG/application_default_credentials.json"`,
   then delete the folder. Set the repository variable `EE_PROJECT` to the project id.

To revoke it, remove "Google Auth Library" under Third-party apps at
myaccount.google.com (that also signs out your local gcloud login), or change
your password.
If the login stops working (password change, revoked, or a Workspace sign-in
policy), the ingest fails loudly and the forecast falls back to station-only
features until the secret is replaced.

Locally, `gcloud auth application-default login
--scopes=https://www.googleapis.com/auth/earthengine,https://www.googleapis.com/auth/cloud-platform`
and `EE_PROJECT` in `.env` are enough.
