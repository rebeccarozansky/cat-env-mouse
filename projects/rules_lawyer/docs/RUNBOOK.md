# Rules Lawyer Operations Runbook

## 1. Fresh Machine Setup & Validation

```bash
cd projects/rules_lawyer
uv sync
cp .env.example .env            # fill in credentials (never commit .env)
uv run rl setup
uv run rl doctor
```

## 2. Rerunning a Failed Stage

Every stage writes its completion status and outputs to the persistent run ledger (`artifacts/ledger.json` locally, `/mnt/runs/ledger.json` on Modal). Re-running a round automatically skips stages marked `done`.

To retry one specific stage (e.g., `train_builder` in round 2):

```bash
uv run rl round run --round 2 --stage train_builder --yes
```

To resume the full detached training loop on Modal after an interruption:

```bash
uv run rl train loop --rounds 4 --yes
uv run rl train status
```

## 3. Rotating Secrets

1. Update the rotated key in `projects/rules_lawyer/.env`.
2. Re-sync Modal Secrets (overwrites in place via `--force`):
   ```bash
   uv run rl setup
   ```
3. If rotating `RL_INGEST_TOKEN`, `MODAL_KEY`, or `MODAL_SECRET`, also update them in **Lovable Cloud → Project Settings → Secrets**.
4. Verify all endpoints and secrets:
   ```bash
   uv run rl doctor
   ```

## 4. Switching Training to Hugging Face Jobs (Backup Capacity)

If Modal credits run low:

1. Ensure `HF_TOKEN` has `job.write` and `repo.write` scopes and create a private Storage Bucket:
   ```bash
   hf buckets create rules-lawyer-runs --private
   ```
2. Edit `projects/rules_lawyer/configs/infra.yaml`:
   ```yaml
   train_provider: hf_jobs
   ```
3. Launch training normally (`rl round run` / `rl train loop`). The orchestrator routes `train` and `merge` to `infra/hf_jobs/runner.py` on `flavor: h200`.

## 5. Switching to the Fallback Model Profile (`gpt-oss-20b`)

If Phase 0 (`rl spike train-merge-serve`) shows merged Inkling-2-Mini cannot be served after training (vLLM, SGLang, and `transformers` all fail):

1. Pass `--model-profile gpt-oss-20b` on CLI commands, or set `default_profile: gpt-oss-20b` in `projects/rules_lawyer/configs/models.yaml`.
2. Record the decision in `docs/DECISIONS.md` and `docs/SPIKE_RESULTS.md`.
3. Re-run `uv run rl submit prepare --model-profile gpt-oss-20b` so `competition/submission.yaml` updates `track: ft-gpt-oss` and `extra.model: unsloth/gpt-oss-20b-BF16`.

## 6. Switching Demo Inference to Modal Fallback

If Baseten deployment fails or runs out of credits:

1. Set `demo_inference: modal` in `projects/rules_lawyer/configs/infra.yaml`.
2. Deploy the Modal ASGI demo + scale-to-zero vLLM fallback:
   ```bash
   uv run rl demo deploy --provider modal --yes
   ```

## 7. Switching to Bypasser Script Mode

If single-turn trajectories are preferred over interactive tool-use trajectories:

1. Set `bypasser_mode: script` in `projects/rules_lawyer/configs/game.yaml`.
2. In `configs/halo/offline_grpo_bypasser.yaml`, `completion_assistant_only` automatically switches to `false` during stage rendering.
