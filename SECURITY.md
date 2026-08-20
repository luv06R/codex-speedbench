# Security policy

## Reporting a vulnerability

Do not open a public issue for a suspected vulnerability or exposed credential.
Use GitHub's private vulnerability reporting feature for this repository. If it
is unavailable, contact the repository owner privately.

Include the affected version or commit, reproduction steps, impact, and any
suggested mitigation. Do not include real credentials or private benchmark
output in the report.

## Sensitive local data

codex-speedbench does not need credentials stored in this repository. Codex
backends reuse the user's external Codex authentication state, while the
Responses backend reads `OPENAI_API_KEY` from the environment.

Treat these as private:

- `.env*`, `.codex/`, `auth.json`, API keys, cookies, and access tokens;
- `benchmarks/`, raw run journals, reports, telemetry, and diagnostic logs;
- stored prompts or model output, including data created with `--store-output`;
- absolute paths, conversation labels, and account-specific model availability.

These paths are excluded by `.gitignore`, but ignore rules do not protect files
that were already committed. Before publishing, inspect `git status` and the
repository history. Revoke and replace any credential that was committed, even
if the commit is later removed.

## Supported versions

Security fixes are applied to the latest version on the default branch.
