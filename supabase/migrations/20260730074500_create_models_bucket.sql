-- Storage bucket for published model artifacts.
--
-- Public read: the Edge Function fetches model-latest.json on cold start, and a
-- public bucket means it needs no credentials to do so. The trees are not
-- sensitive -- they are derived from data that is already publicly readable, and
-- the station's own readings are on the website.
--
-- Writes still require the service role, so only the retraining job can publish.
insert into storage.buckets (id, name, public)
values ('models', 'models', true)
on conflict (id) do nothing;
