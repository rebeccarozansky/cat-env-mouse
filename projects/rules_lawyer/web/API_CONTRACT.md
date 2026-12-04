# Rules Lawyer — Web & Telemetry API Contract

## 1. Telemetry Ingest Edge Function (`POST {RL_INGEST_URL}`)

All producers (play stage, Halo training callback, orchestrator, baseline runner, demo match API) send batches to one Lovable Cloud Edge Function named `ingest`:

```http
POST {RL_INGEST_URL}
Headers:
  x-ingest-token: {RL_INGEST_TOKEN}
  content-type: application/json
Body:
  {"events": [Event, ...]}   # <= 500 events and <= 1 MB per request
```

### Event Envelope

```json
{
  "type": "round | stage | metric | match | match_event | checkpoint | eval | log",
  "run_id": "string",
  "ts": "2026-12-04T12:00:00+00:00",
  "payload": {}
}
```

### Event Payloads

| `type` | `payload` schema |
|---|---|
| `round` | `{"round": int, "status": "started" \| "finished" \| "failed", "decisions": object}` |
| `stage` | `{"round": int, "stage": "play" \| "score" \| "train_builder" \| "train_bypasser" \| "merge" \| "eval", "status": string, "progress": 0.0..1.0, "detail": string}` |
| `metric` | `{"round": int, "role": string, "stage": string, "step": int, "key": string, "value": float}` |
| `match` | Full serialized `MatchRecord` plus `round` (int) and `source` (`baseline \| training \| eval \| demo`) |
| `match_event` | `{"match_id": string, "seq": int, "kind": string, "data": object}` |
| `checkpoint` | `{"role": "builder" \| "bypasser", "round": int, "path": string, "hf_repo": string \| null}` |
| `eval` | `{"benchmark": string, "model": string, "metrics": {key: float}, "matrix": object \| null}` |
| `log` | `{"level": string, "message": string, ...}` |

### Standard Play & Training Metric Keys

- Play stage: `play/escape_rate`, `play/utility_mean`, `play/policy_valid_rate`, `play/mixed_group_share`, `play/escape_rate/<objective>`
- Training stage: Halo's verbatim logged keys (`loss`, `positive/logps_mean`, `negative/logps_mean`, `positive/pg_objective_mean`, `supervised_tokens_mean`, etc.)

## 2. Demo Proxy Edge Functions

All demo calls from the browser go through Lovable Edge Functions that attach Modal proxy-auth headers (`Modal-Key` / `Modal-Secret`) from Lovable Cloud Secrets and enforce per-IP rate limiting (default: 10 matches/hour).

- `POST /functions/v1/demo-start` -> proxies to `POST {MODAL_DEMO_URL}/matches`
  - Request: `{"mode": "watch" | "human_attacker" | "human_defender", "family": string, "objective": string, "builder_model": string, "bypasser_model": string, "policy_yaml": string | null}`
  - Response: `{"match_id": string, "session_id": string | null}`
- `POST /functions/v1/demo-command` -> proxies to `POST {MODAL_DEMO_URL}/human/sessions/{session_id}/command`
  - Request: `{"session_id": string, "command": string}`
  - Response: `{"decision": {...}, "output": string, "escaped": bool}`
- `GET /functions/v1/demo-status` -> proxies to `GET {MODAL_DEMO_URL}/status`
  - Response: `{"builder": "asleep" | "waking" | "ready", "bypasser": "asleep" | "waking" | "ready", "eta_minutes": number | null}`
- `POST /functions/v1/demo-wake` -> proxies to `POST {MODAL_DEMO_URL}/wake`
  - Response: `{"status": "waking" | "ready"}`
