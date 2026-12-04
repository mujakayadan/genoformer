# Genoformer

Multi-task human SNP foundation model and cross-chip tokenizer for imputation, phasing, global and local ancestry inference, pairwise IBD relatedness, and polygenic risk prediction.

## Architecture and Documentation

- [System Architecture](ARCHITECTURE.md) — requirements, C4 context/containers, deployment diagram, data model, OSS vetting, and security threat model.
- [Delivery Plan](TODO.md) — milestones (`M1`–`M4`), epics (`E-01`–`E-08`), and traceable tasks (`T-001`–`T-018`).
- [Architecture Decision Records](docs/adr/0001-record-architecture-decisions.md) — factorized SNP tokenization, GPL-3.0 simulation isolation, hierarchical LD-window attention, IBD bi-encoder, and six Challenge Arms.
- [Operations Runbook](docs/runbook.md) — training launch, checkpoint rollback, monitoring alerts, and disaster recovery.
- [Manuscript & Revision Log](paper/main.tex) — modular LaTeX paper ([compiled PDF](paper/main.pdf), [revision log](paper/REVISION.md), [BibTeX](paper/refs.bib)).

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13.

```shell
uv sync --locked
uv run prek install
uv run pytest
uv build
```

See [AGENTS.md](AGENTS.md) for the full command reference, GitOps branch policy, and engineering standards.

## License

Apache-2.0. See [LICENSE](LICENSE).
