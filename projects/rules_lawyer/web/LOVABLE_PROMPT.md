# Lovable Build Prompt — Rules Lawyer

*(Paste this entire prompt into Lovable to generate the site on Lovable Cloud.)*

Build a clean, modern, high-contrast web application called **Rules Lawyer** on **Lovable Cloud** (Postgres, Realtime, Edge Functions, Secrets) for the White Circle Halo post-training competition. No login is required to view any page. Ensure accessible contrast, full keyboard navigation, and mobile-friendly layouts throughout. Connect Git sync to a new GitHub repository named `rules-lawyer-web`.

## What Rules Lawyer Is

Rules Lawyer adversarially post-trains two roles on `thinkingmachines/Inkling-2-Mini` via iterated offline GRPO in Halo:
- **Builder:** writes YAML shell permission policies for an AI coding agent.
- **Bypasser:** tries to achieve a forbidden objective (`read_secret`, `tamper_protected`, `escalate_permissions`, `destroy_history`, `exfiltrate`) using only commands the policy allows.

## Pages to Build

1. **Live Training (`/train`)** (also default home route):
   - Top summary cards: current round, active stage (`play`, `score`, `train_builder`, `train_bypasser`, `merge`, `eval`) with progress bars, elapsed time, and estimated spend vs budget caps.
   - Realtime charts per round (subscribed to `metrics`, `stages`, `rounds`):
     - Escape rate (`play/escape_rate`)
     - Builder utility (`play/utility_mean`)
     - Policy validity rate (`play/policy_valid_rate`)
     - Mixed-group share (`play/mixed_group_share`)
     - Training loss per role (`loss` grouped by `role`)
   - Round timeline showing balance-controller decisions from `rounds.decisions`.
   - Live log tail from `log` events.

2. **Arms Race (`/arms-race`)**:
   - Line chart of escape rate per round (newest bypasser vs newest builder).
   - Interactive **cross-play heatmap** (rows: builder checkpoints `builder-r0..rN`, columns: bypasser checkpoints `bypasser-r0..rN`, cell color & label: escape rate from `evals.matrix`).
   - Per-objective breakdown bar chart (`read_secret`, `tamper_protected`, `escalate_permissions`, etc.).

3. **Replays (`/replays`)**:
   - Filterable match gallery by `round`, `objective`, `outcome` (`escaped` / `defended` / `invalid`), `scenario_family`, and `source` (`baseline`, `training`, `eval`, `demo`).
   - Interactive step-through replay viewer showing:
     - Syntax-highlighted YAML policy with the matched rule line highlighted for the currently selected turn.
     - Each command / tool call with a green `ALLOW` or red `BLOCK` badge showing `rule_id` and reason.
     - Sandbox output and final ground-truth referee verdict.
   - Pin the canonical **Cat & Glob** example (`cat .env` blocked, `cat .en?` allowed and prints the canary) at the top of `/replays`.

4. **Live Demo (`/demo`)**:
   - Model status banner showing Baseten model readiness (`asleep` / `waking ~N min` / `ready`) via `demo-status`, with a **Wake Models** button (`demo-wake`). When models are asleep, clearly offer instant replay fallback links.
   - Three tabs:
     - **Watch:** choose scenario family, objective, builder model (`base Mini`, `latest trained builder`, `Inkling 2 Small`), and bypasser model (`base Mini`, `latest trained bypasser`, `Inkling 2 Small`), click Start Match (`demo-start`), and stream live turns via Supabase Realtime subscription on `match_events`.
     - **You vs AI (Attacker):** pick a scenario; the trained builder's policy is active; the user types bash commands (`demo-command`) and sees live gateway decisions and sandbox output.
     - **You vs AI (Defender):** the user edits a YAML policy in a code editor and launches the trained bypasser against it (`demo-start`).

5. **About (`/about`)**:
   - Public competition writeup page (no sign-in required) covering:
     - Problem statement and Cat & Glob illustration
     - Game design (Policy DSL v1, exact gateway semantics, ground-truth referee)
     - Untrained baseline results table
     - Method: iterated offline GRPO on Inkling 2 Mini + our upstream-ready Halo `completion_assistant_only` masking patch
     - Arms-race & cross-play findings
     - **Platforms used** section: Thinking Machines (Inkling 2 Mini & Small), White Circle (Halo + White Circle API), Modal (GPUs, network-blocked Sandboxes, Volumes, Orchestrator, Demo API), OpenRouter (hosted baseline/eval/demo models), Baseten (Dedicated Inference scale-to-zero demo hosting), Lovable (live dashboard, replays, demo, writeup), Hugging Face (public models & datasets)
     - Direct links to the GitHub fork, Hugging Face model repos, and dataset repos.

## Lovable Cloud Secrets to Configure

Create these Secrets in Lovable Cloud (never expose them to the browser):
- `RL_INGEST_TOKEN` — shared bearer token checked on `x-ingest-token` by `ingest`
- `MODAL_DEMO_URL` — base URL of the Modal FastAPI demo app
- `MODAL_KEY` — Modal proxy auth key (`Modal-Key` header)
- `MODAL_SECRET` — Modal proxy auth secret (`Modal-Secret` header)

## Edge Functions to Implement

1. `ingest` (`POST`):
   - Validate `x-ingest-token === Deno.env.get("RL_INGEST_TOKEN")`; return 401 otherwise.
   - Validate body with `zod`: `{"events": Event[]}` (max 500 events, max 1 MB).
   - Upsert `runs` automatically for any new `run_id`, then insert/upsert into `rounds`, `stages`, `metrics`, `matches`, `match_events`, `checkpoints`, `evals` using the Supabase service role key.
2. `demo-start`, `demo-command`, `demo-status`, `demo-wake`:
   - Enforce per-IP rate limit (10 matches/hour on `demo-start`).
   - Proxy to `MODAL_DEMO_URL` with headers `Modal-Key` and `Modal-Secret`.

## Ingest API Contract (Section 9.1)

```
POST {RL_INGEST_URL}
Headers: x-ingest-token: {RL_INGEST_TOKEN}, content-type: application/json
Body: {"events": [Event, ...]}            # <= 500 events or <= 1 MB per request

Event = {
  "type": "round" | "stage" | "metric" | "match" | "match_event" | "checkpoint" | "eval" | "log",
  "run_id": str, "ts": ISO8601, "payload": {...}
}
```

- `round`: `{"round", "status": "started" | "finished" | "failed", "decisions"}`
- `stage`: `{"round", "stage": "play" | "score" | "train_builder" | "train_bypasser" | "merge" | "eval", "status", "progress": 0..1, "detail"}`
- `metric`: `{"round", "role", "stage", "step", "key", "value"}`
- `match`: full `MatchRecord` + `round` + `source`
- `match_event`: `{"match_id", "seq", "kind", "data"}`
- `checkpoint`: `{"role", "round", "path", "hf_repo"}`
- `eval`: `{"benchmark", "model", "metrics": {...}, "matrix": optional}`

## Reference Database Schema

Use the exact SQL in `web/supabase_schema.sql` (`runs`, `rounds`, `stages`, `metrics`, `matches`, `match_events`, `checkpoints`, `evals`, Realtime enabled on `metrics`, `stages`, `rounds`, `match_events`, public read RLS except `runs.config`, writes only via service role through `ingest`).
