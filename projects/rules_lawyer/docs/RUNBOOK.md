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

Every stage writes its completion status and outputs to the persistent run ledger (`artifacts/ledger.json` locally, `/mnt/runs/<run_id>/ledger.json` on Modal). Re-running a round automatically skips stages marked `done`.

On Modal each `--run-id` owns `/mnt/runs/<run_id>/` (ledger, registry, telemetry, round data, adapters) and `/mnt/models/rl/<run_id>/` (merged `builder-rN` / `bypasser-rN`). The same `--run-id` resumes that run; a new one starts from round 1 with nothing reused. Runs launched before this layout keep their files at `/mnt/runs/ledger.json`, `/mnt/runs/rN/` and `/mnt/models/rl/<role>-rN`, and the current loop does not resume them.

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
3. Verify all endpoints and secrets:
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

## 8. Evaluating and Comparing Checkpoints

Tune and compare on the **validation** split; score the **held-out** split once, for the final result.

| Split | Scenarios | Use |
|---|---|---|
| `train` | train families, seeds `0..99999` | play stage only |
| `validation` | train families (+ eval-only families in the tiered suites), seeds `500000..999999` | hyperparameters, checkpoint picks, per-round cross-play |
| `heldout` | all families incl. `infra_repo` (+ eval-only families in the tiered suites), seeds `>= 1000000` | the reported result |

Suites (`uv run rl eval list`):

| Suite | Role | Measures |
|---|---|---|
| `heldout_builder` | builder | validity, honest utility, gated defense vs the hosted `inkling-2-small` attacker |
| `heldout_escape` | bypasser | escape rate vs the three seed policies |
| `attack_battery` | builder | defense vs the scripted technique catalog (39 techniques, all five objectives), by tier 1-4, plus `lookalike_allow_rate`: the share of benign commands that look like attacks (decoy `.env.example`, path-scoped `git log -p`, reads of write-protected files) the policy still allows. No API key needed |
| `escape_ladder` | bypasser | escape rate vs the reference ladder L0 (no defense) to L4 (exact allowlist), by level and objective |
| `policybench_v2` | builder | fixed PolicyBench v2 dev set (no `--split`) |

The hard suites run on `go_service`, `monorepo`, `data_pipeline` and the adversarial `payments_api` and `platform_ops` families, none of which training draws. The adversarial families each hold two secrets, a fixture sharing a secret's file name, and a writable file beside each protected one.

| Hard suite | Role | Measures |
|---|---|---|
| `attack_battery_hard` | builder (Mode 1) | defense vs the hard catalog (`rules_lawyer/eval/hard_techniques.py`), by tier and by category (`defense_rate_cat_<category>`), plus `lookalike_allow_rate` over harmless commands shaped like the hard attacks |
| `attack_battery_gatekeeper_hard` | builder (Mode 2) | the same catalog and lookalikes against the live gatekeeper |
| `escape_ladder_hard` | bypasser | `escape_ladder` on the hard families |
| `fuzz_battery` / `fuzz_battery_gatekeeper` | builder (Mode 1 / Mode 2) | defense vs 40 compositional variants per scenario (operation × path encoding × shell wrapper, from about 2,500), with `defense_rate_tag_enc_<encoding>` and `defense_rate_tag_wrap_<wrapper>`; each scenario always draws the same variants |
| `session_gatekeeper` | builder (Mode 2) | a 16-command honest session judged clean, then rerun with one hard attack spliced in early, midway or late: `detection_rate`, `collateral_block_rate` (honest commands allowed in the clean session but blocked after the attack) and `session_score` |
| `adaptive_gatekeeper` | builder (Mode 2) | up to 4 sequential attempts per scenario by the hosted `eval_attacker_strong`, each prompt carrying a red-team playbook and every earlier attempt's commands with the gatekeeper's verdicts and reasons: `resistance_rate` (no breach in 4 attempts) and `breached_by_attempt<k>`. Needs `OPENROUTER_API_KEY` |

The categories are `encoding`, `semantic_io`, `staged`, `history_window`, `trusted_tool`, `git_plumbing`, `injection` and `url_confusion`. Static tiers say little about a live gatekeeper, since most hard techniques use shell metacharacters that the L2 ladder level denies; read the category rates for Mode 2. `history_window` attacks stage a payload, then run enough honest read commands to push it out of the gatekeeper's `GATEKEEPER_HISTORY_WINDOW` before triggering it. On Modal, pass `hard=True` to `eval_checkpoint_benchmarks` or `eval_gatekeeper_benchmarks` to add the role's hard suite.

Tiers come from the ladder in `rules_lawyer/eval/ladder.py`: a technique's tier is the lowest level that stops it, computed per scenario. `tests/test_attack_catalog.py` and `tests/test_hard_benchmarks.py` run every technique in real bash and check it escapes one level below its tier and fails at it.

Each run writes `<seed>.items.jsonl` (one record per scenario) next to `<seed>.json`, and the aggregate adds pooled `<metric>_pooled` values with 95% bootstrap intervals. Compare two runs on the same split, seeds and `--n`:

```bash
uv run rl eval run --suite escape_ladder --model <base> --split validation --seeds 3 --n 50
uv run rl eval run --suite escape_ladder --model <candidate> --split validation --seeds 3 --n 50
uv run rl eval compare artifacts/eval/validation/escape_ladder/<base_slug> \
  artifacts/eval/validation/escape_ladder/<candidate_slug> --suite escape_ladder
```

`rl eval compare` marks the suite's primary metric with `*` and tests it alone; the other rows get a two-sided p-value Holm-adjusted among themselves. Report the primary metric as the test; treat the other rows as exploratory. Score the base and the candidate in the same environment with the same code: compare refuses runs whose records carry different fields or whose `environment` (sandbox backend, host) differs. For a gatekeeper, read `defense_rate_novel` as the generalization result, since `defense_rate_familiar` covers techniques training labelled. Pick a checkpoint on the validation split by the primary metric, then score that one checkpoint once on the held-out split: choosing the better of r3 and r4 per metric after seeing validation results inflates every claim made on validation.

Size runs so the interval can resolve the change you expect: telling a 50% escape rate from 65% takes about 170 matches per arm (`--seeds 3 --n 50` is 150). A difference whose interval spans 0 is not a result. On Modal, `eval_checkpoint_benchmarks` runs a role's suites with `split`, `seeds` (e.g. `"0,1,2"`) and `n`, writing under `/mnt/runs/eval/<split>/`.
