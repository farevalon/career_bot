## Summary
<!-- What changed and why. -->

## Checklist (required before requesting review)
- [ ] `.gitignore` updated for any new generated, local or secret files
- [ ] `CLAUDE.md` updated if architecture, commands or conventions changed
- [ ] `README.md` updated if setup or usage changed
- [ ] `CHANGELOG.md` entry added under this PR, including the OpenRouter usage line from
      `uv run python scripts/openrouter_usage.py`
- [ ] `uv run pre-commit run --all-files` passes (same checks as CI)
- [ ] Docs in `docs/` (developers) and `pages/` (users) updated if behaviour changed
