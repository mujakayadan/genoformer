# Genoformer: agent guide

Multi-task human SNP foundation model and cross-chip tokenizer for imputation, phasing, ancestry, relatedness, and polygenic risk.

## Stack

- Python 3.13, managed by **uv** (environments, dependencies, lockfile, commands)
- **Ruff** for linting and formatting, **ty** for type checking, **pytest** for tests
- **prek** for git hooks (`.pre-commit-config.yaml`)
- Typed package (`py.typed`); `uv build` produces a wheel

## Layout

- `src/genoformer/`: the importable package (src layout, installed editable by `uv sync`)
- `tests/`: pytest suite
- `src/genoformer/py.typed` marks the package as typed
- A process is `src/genoformer/__main__.py`: it calls a function and exits with that function's status. Run it with `uv run python -m genoformer`
- A command name is a `[project.scripts]` entry in `pyproject.toml` pointing at that function

## Commands

```shell
uv sync                          # install / update the environment
uv run ruff format .             # format
uv run ruff check --fix .        # lint
uv run ty check                  # type check
uv run pytest                    # tests with coverage
uv run prek run --all-files      # every git hook
uv build                         # wheel and sdist
```

Verification sequence: `uv run ruff format --check . && uv run ruff check . && uv run ty check && uv run pytest && uv lock --check`

## Conventions

- Add dependencies with `uv add <pkg>` (dev: `uv add --dev <pkg>`); remove with `uv remove`. Never use `pip install` or edit `uv.lock` by hand.
- Use built-in generics and `X | None`; annotate every public function.
- Prefer `pathlib` over `os.path`.

## Working agreements

- Run the full verification sequence above before declaring work done. Fix failures you caused; report pre-existing or environment failures separately.
- Add or update tests with every behavior change.
- `ARCHITECTURE.md` is the system design and `TODO.md` the delivery plan, when the project has them (the `architecture-blueprint` skill writes both after scaffolding, with ADRs in `docs/adr/` and `docs/runbook.md`). Before a task, read its `TODO.md` entry and the sections and ADRs it traces. A change to the design updates `ARCHITECTURE.md` in the same pull request, and a new or changed decision updates its ADR. The pull request that completes a task checks its acceptance criteria and references its issue (`Closes #n`), which closes when the change reaches `main`.
- Keep imports at the top of the module.
- Never commit `.env` files, credentials, tokens or generated secrets.
- This project was generated from a Copier template. Do not edit `.copier-answers.yml`; pull template improvements with `uvx copier update --trust` on a clean working tree.
- Use the Context7 MCP server when you need current library or API documentation.

## Engineering standards

These are the standards of the [ops plugin suite](https://github.com/mujakayadan/cursor-ops-plugins), which loads in every Cursor workspace: guardrails and audit (`ops-core`), provider operations, scaffolding, Mermaid and LaTeX authoring, and the `ops-standards`, `ops-docs`, `ops-security` and `ops-performance` reviews that check every change against these standards. `ops-control` reports what is loaded and lets you adjust it.

### Clean code, current state only

- **Only the latest state.** Code, comments, docs, rules, skills, READMEs and notes describe how things are now. Never narrate history or corrections, such as "previously", "no longer", "was renamed", "now uses", "we changed", "correction", "as of v2" or "replaces the old …". Git history and PRs are the record; anyone interested can read them there. The one exception is changelogs generated from commits.
- **No backward compatibility inside the codebase.** When you change a name, signature, format, config key or behavior, update every caller, test, doc and example in the same change. Delete the old path. Don't add aliases, shims, deprecation wrappers, fallbacks for old formats, `v1`/`legacy`/`old` duplicates or migration notes. Published contracts that outside clients depend on, such as a public API or a released package, change only as the user decides.
- **No dead code.** Delete unused functions, parameters, flags, branches, files, assets, config and dependencies. Never comment code out. Don't leave TODO/FIXME markers: finish the work, or say in your reply what remains.
- **Clean code.** Clear, intention-revealing names. Small functions and modules with one responsibility each. No duplication; extract the shared piece. Early returns over deep nesting. Explicit types at boundaries. Errors handled or surfaced, never swallowed. Match the surrounding code's idioms, formatting and comment density.
- **Comments state constraints the code can't show**, such as why a limit exists or what an external system requires. They don't restate the code, explain where it came from, or argue that a change is correct.
- **Portable and impersonal.** Shared code, docs, tests and examples hold nothing specific to one person or machine: no home paths such as `C:\Users\<name>` or `/home/<name>`, no folders tied to one drive letter, no user names, emails, account or tenant IDs, no local time zones. Derive them at runtime (home directory, environment, config) or use neutral placeholders such as `~/code/app` (`C:\code\app` where an absolute Windows path is required), `<account-id>` and `example.com`. Personal values belong in the user's own config and notes.
- **No leftovers.** No debug output, `debugger` statements, stray scratch files, or lint and type suppressions without a stated reason.
- **Log diagnostics, print results.** Libraries, servers, hooks and tools record diagnostics with a level, a timestamp and a component, on stderr or through a logger. They do not use `print` or `console.log` for that, and they never log secrets. A program's result is stdout. A usage error is stderr.

### Docs match the code

- **Same change, same turn.** When you change behavior, names, options, config keys, defaults, paths, commands, tool lists or counts, find and update every doc that describes them in the same turn: READMEs, guides, rules, skills, config references, examples, help text and code comments. Search for the old name with `rg` before you finish.
- **Delete, don't annotate.** When a feature, option or file goes away, delete its documentation. Don't mark it as removed or deprecated.
- **Document new user-facing behavior** where users will look for it, in the existing structure. Don't create new doc files unless asked.
- **Current state only.** Docs describe how things work now, with no history, migration notes or "previously". Git history keeps the past. Changelogs generated from commits are the exception.
- **Verifiable.** Commands, paths, file names, links and examples must work as written. Prefer facts the reader can check over claims.

### Secure by default

- Treat every input from users, files, the network, tools and model output as untrusted: validate it at the boundary and encode it for the sink (SQL parameters, argument arrays instead of shells, HTML escaping, path normalization within an allowed root).
- Check authorization on the server for every action and object, not just authentication. Deny by default.
- Never write secrets, tokens or credentials into code, config, logs, tests or error messages. Read them from the environment or a secret manager.
- Keep personal data out of the repository: real people's emails, names, phone numbers and account or tenant IDs don't go into code, fixtures or examples. Use placeholders.
- Use vetted crypto (TLS verification on, SHA-256+ for integrity, a password KDF for passwords, CSPRNG for tokens) and safe parsers (no unsafe deserialization).
- Pin every third-party ref to an immutable id, on a current stable release. A registry package is an exact version, or a version inherited from a pinned bill of materials, with a committed lockfile and a frozen install. Python may use a lower bound when `uv.lock` is committed and CI runs `uv sync --locked`. A GitHub Action, git dependency or container base image is a full commit SHA or an image digest, with the version tag written beside it. No `latest`, branch, snapshot or npm range (`^`, `~`, `*`). `runs-on: ubuntu-latest` stays, because GitHub retires concrete runner images. A runtime floor (`engines`, `requires-python`) may be a lower bound. Publishing a `:latest` tag of an image you build is for consumers; a build you run does not pull one. Bumps are reviewed pull requests.
- Minimize dependencies, CI permissions and container privileges.

### Performance aware

- Know the size of the data each code path handles. Prefer linear or better work, and index with a Map or Set instead of scanning a list inside a loop.
- Batch I/O: no database or network call per item (N+1). Paginate or limit queries and select only the needed columns.
- Keep hot paths non-blocking: no synchronous file or process I/O or sleeps in servers, handlers or render paths. Run independent async work concurrently, with a bound.
- Cache only with a clear key, invalidation and size limit. Release listeners, timers, streams and connections you open.
- Don't micro-optimize cold code or trade readability for unmeasured gains. When it matters, measure before and after.

## Branches and releases (GitOps)

- `main` is production and `dev` is integration; both change only through pull requests, and `pr-policy` CI enforces the rules below. Never commit or push to `main`, `dev`, `qa` or `staging` directly; the git hooks refuse it.
- Work on `<github-user>/<type>/<kebab-name>` branches cut from `dev`, with type one of `feat`, `fix`, `chore`, `docs`, `refactor`, `perf`, `test`, `build`, `ci`, `style`, `revert`, `hotfix`. Example: `octocat/feat/health-check`. Concurrent agents use separate checkouts (linked git worktrees) so they do not share a working tree. After the pull request merges, remove that worktree and delete the local work branch. Leave the checkout clean. Environment branches stay.
- Feature PRs target `dev`. The agent squash-merges them when checks are green. `main` accepts PRs only from `dev` (or `qa`/`staging`) and Dependabot, with a merge commit. The user approves that merge or merges it. Promotions flow one way from `dev` to `main`. One concern per PR; leave unrelated dirty files out of the commit.
- PR titles and commit messages follow Conventional Commits (`feat(api): add health check`); the `release` workflow computes semver tags (`vX.Y.Z`) and release notes directly on `main` when `dev` merges into `main`. Local push hooks run lint and tests; never `--no-verify`.
- Link issues in the PR body (`Closes #12`).
