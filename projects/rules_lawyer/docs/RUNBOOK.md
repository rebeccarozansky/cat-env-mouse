# Rules Lawyer Operations Runbook

*(Expanded in Phase 6–11 as infrastructure lands.)*

## Initial Setup

```bash
cd projects/rules_lawyer
uv sync
cp .env.example .env
# Populate credentials in .env
uv run rl setup
uv run rl doctor
```

## Budget Guard

Every command that allocates GPUs or makes bulk paid API calls prints an estimate and refuses to run without `--yes`. If projected spend exceeds the provider cap in `configs/infra.yaml`, pass `--allow-overspend` only after updating team budget tracking.
