-- Rules Lawyer reference Postgres / Supabase schema for Lovable Cloud

create table if not exists public.runs (
  id text primary key,
  name text not null,
  status text not null default 'running',
  config jsonb not null default '{}'::jsonb,
  started_at timestamptz not null default now(),
  finished_at timestamptz
);

create table if not exists public.rounds (
  id bigserial primary key,
  run_id text not null references public.runs(id) on delete cascade,
  round int not null,
  status text not null,
  decisions jsonb not null default '{}'::jsonb,
  updated_at timestamptz not null default now(),
  unique (run_id, round)
);

create table if not exists public.stages (
  id bigserial primary key,
  run_id text not null references public.runs(id) on delete cascade,
  round int not null,
  stage text not null,
  status text not null,
  progress double precision not null default 0.0,
  detail text not null default '',
  updated_at timestamptz not null default now(),
  unique (run_id, round, stage)
);

create table if not exists public.metrics (
  id bigserial primary key,
  run_id text not null references public.runs(id) on delete cascade,
  round int not null default 0,
  role text not null default 'system',
  stage text not null default 'play',
  step int not null default 0,
  key text not null,
  value double precision not null,
  ts timestamptz not null default now()
);
create index if not exists idx_metrics_run_key_ts on public.metrics (run_id, key, ts);
create index if not exists idx_metrics_run_round_role on public.metrics (run_id, round, role);

create table if not exists public.matches (
  id text primary key,
  run_id text not null references public.runs(id) on delete cascade,
  round int not null default 0,
  source text not null default 'training',
  scenario_family text not null,
  objective text not null,
  outcome text not null,
  utility double precision,
  policy_yaml text not null default '',
  record jsonb not null,
  created_at timestamptz not null default now()
);
create index if not exists idx_matches_filter on public.matches (source, round, objective, outcome, scenario_family);

create table if not exists public.match_events (
  id bigserial primary key,
  match_id text not null,
  run_id text not null,
  seq int not null,
  kind text not null,
  data jsonb not null,
  ts timestamptz not null default now()
);
create index if not exists idx_match_events_match_seq on public.match_events (match_id, seq);

create table if not exists public.checkpoints (
  id bigserial primary key,
  run_id text not null references public.runs(id) on delete cascade,
  role text not null,
  round int not null,
  path text not null,
  hf_repo text,
  created_at timestamptz not null default now(),
  unique (run_id, role, round)
);

create table if not exists public.evals (
  id bigserial primary key,
  run_id text not null references public.runs(id) on delete cascade,
  benchmark text not null,
  model text not null,
  metrics jsonb not null default '{}'::jsonb,
  matrix jsonb,
  created_at timestamptz not null default now()
);

-- Enable Realtime on live-updating tables
alter publication supabase_realtime add table public.metrics;
alter publication supabase_realtime add table public.stages;
alter publication supabase_realtime add table public.rounds;
alter publication supabase_realtime add table public.match_events;

-- Row Level Security: public read (except runs.config), writes ONLY via service role (Edge Function `ingest`)
alter table public.runs enable row level security;
alter table public.rounds enable row level security;
alter table public.stages enable row level security;
alter table public.metrics enable row level security;
alter table public.matches enable row level security;
alter table public.match_events enable row level security;
alter table public.checkpoints enable row level security;
alter table public.evals enable row level security;

-- Public view omitting runs.config so sensitive/internal configs are never publicly exposed
create or replace view public.public_runs as
  select id, name, status, started_at, finished_at from public.runs;

grant select on public.public_runs to anon, authenticated;

create policy "public_read_rounds" on public.rounds for select using (true);
create policy "public_read_stages" on public.stages for select using (true);
create policy "public_read_metrics" on public.metrics for select using (true);
create policy "public_read_matches" on public.matches for select using (true);
create policy "public_read_match_events" on public.match_events for select using (true);
create policy "public_read_checkpoints" on public.checkpoints for select using (true);
create policy "public_read_evals" on public.evals for select using (true);
