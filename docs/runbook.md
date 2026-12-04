# Genoformer runbook

| | |
|---|---|
| Service owner | Genoformer maintainers (`mujakayadan/genoformer`) |
| On-call rotation | Primary maintainer via GitHub Issues / Alerts |
| Escalation | Maintainer lead (infrastructure and data governance) |
| Dashboards | MLflow UI (`http://localhost:5000`), Grafana GPU/Training dashboard |

## Deploy

Genoformer ships as an Apache-2.0 Python package (`uv build`) and reproducible training/evaluation CLI:

1. **Package release:** All work merges via `<user>/<type>/<name>` branch → PR to `dev` (squash-merge after `verify` and `pr-policy` pass) → promote PR `dev` → `main`. Merging to `main` triggers `.github/workflows/release.yml` to publish a SemVer Git tag and GitHub Release.
2. **Local / Phase 1 Training Launch:**
   ```shell
   uv sync --locked
   uv run torchrun --nproc_per_node=8 -m genoformer.train --config configs/phase1_base.toml
   ```
3. **Verify environment health:**
   ```shell
   uv run ruff format --check . && uv run ruff check . && uv run ty check && uv run pytest && uv lock --check
   ```

## Rollback

1. **Model checkpoint rollback:** Repoint the MLflow model alias (`@production` / `@champion`) to the previous validated checkpoint SHA and update the inference config manifest.
2. **Code rollback:** Open a `revert` PR targeting `dev` (`git revert <sha>`), verify CI passes, squash-merge to `dev`, and promote `dev` → `main`. Never force-push `main` or `dev`.
3. **Vector index rollback:** Switch Qdrant collection alias (`ibd_haplotype_index`) back to the previous snapshot tag (`ibd_haplotype_index_v<prev>`).

## Configuration and secrets

- All runtime secrets (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `MLFLOW_TRACKING_TOKEN`, `QDRANT_API_KEY`) are injected via environment variables or CI OIDC; never commit `.env` files or credentials.
- Public genomic datasets (1000G, HGDP) are fetched via pinned HTTPS URLs with SHA-256 verification. Controlled-access biobank credentials stay strictly inside encrypted institutional compute enclaves.
- Rotate object-storage and MLflow tokens quarterly or immediately upon suspected exposure; revoke old IAM access keys after verifying active jobs pick up the new credentials.

## Monitoring and alerts

| Alert | Severity | Meaning | First response |
|---|---|---|---|
| `GenoformerLossNaN` | Critical | Training loss diverged (`NaN` or `Inf`) across >= 2 consecutive steps | Inspect last MLflow gradient norm logs; halt `torchrun` job; resume from last verified checkpoint with 0.5x LR and check Zarr shard checksums |
| `GpuUtilizationLow` | Warning | Mean GPU SM utilization < 60% for > 15 min during training | Check dataloader worker count (`num_workers`) and S3/Zarr prefetch throughput; inspect `iostat` and network saturation |
| `CrossChipDriftHigh` | High | Challenge Arm E same-sample 23andMe-v5 vs. AncestryDNA-v2 cosine similarity drops below 0.95 | Verify canonical GRCh38 strand-flip table and probe mask SHA-256; run `uv run pytest tests/test_tokenizer_parity.py` |
| `ImputationRegression` | High | Challenge Arm A R² drops > 0.01 vs. pinned baseline on 1000G holdout | Block checkpoint promotion; diff `configs/` and tokenizer vocabulary hash against previous `@champion` run |
| `QdrantIndexLatencyHigh` | Warning | p95 IBD vector query latency > 150 ms | Check Qdrant HNSW `ef` parameter, RAM pressure, and shard balance; trigger index compaction or scale read replicas |

## Incident response

1. **Severity classification:**
   - **SEV-1:** Potential genomic PII/controlled-biobank data exposure or corrupted release artifact. Immediately revoke credentials/pull artifact, isolate host, and audit access logs.
   - **SEV-2:** Broken `main` CI, silent tokenization strand-flip bug, or checkpoint corruption.
   - **SEV-3:** Non-blocking training job OOM or slow dataloader.
2. **Triage:** Capture failing command, exact git SHA, config file, and Zarr manifest checksum; log an incident issue on GitHub (without pasting any genomic sample IDs or user data).
3. **Post-incident review:** Add a regression test in `tests/` and update `ARCHITECTURE.md` / ADRs if a design constraint changed.

## Backup and restore

- **Zarr v3 synthetic shards:** Immutable and reproducible from pinned simulation seeds (`seed`, `stdpopsim` catalog version, genetic map SHA-256). Object storage uses versioning; regenerate corrupted shards deterministically if needed.
- **Model checkpoints (`safetensors`) & MLflow metadata:** Daily S3 cross-region replication (or local RAID/offsite sync for Phase 1); PostgreSQL MLflow backend backed up daily with 30-day retention.
- **Restore drill:** Quarterly test restoring the latest `@champion` checkpoint + MLflow metadata into a clean workspace and running the 1000G chr22 smoke evaluation.

## Disaster recovery

- **Object storage / compute node loss:** Phase 1 jobs resume from the latest periodic checkpoint (`save_every_steps = 2000`) on a replacement GPU host by pulling the pinned container/environment (`uv sync --locked`) and pointing to the replicated checkpoint URI.
- **RPO / RTO targets:** Training state RPO <= 1 hour (checkpoint interval); inference/vector index RPO <= 24 hours, RTO <= 4 hours.

## Routine operations

- **Weekly:** Review Dependabot / `uv lock` security updates and run `uv run prek run --all-files`.
- **Per-milestone:** Run all six Challenge Arm benchmarks (`Arm A`–`Arm F`), update `paper/sections/experiments.tex` and `paper/REVISION.md`, and verify `architecture_check`.
- **Quarterly:** Rotate storage/tracking credentials, audit license compliance (`uv export` check for zero GPL contagion in runtime wheel), and run restore drill.
