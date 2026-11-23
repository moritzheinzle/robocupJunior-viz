# Agent chunk protocol (web UI migration, epic #10)

Every implementation chunk of `docs/WEB_MIGRATION_PLAN.md` follows this protocol.

1. **Base.** You're in a git worktree that may be based on `master`. FIRST run `git fetch origin && git reset --hard origin/ui-rework`, then `git switch -c feat/<chunk-id>-<slug>` (e.g. `feat/p0.2-streams`).
2. **Read** `CLAUDE.md`, `docs/WEB_UI_DECISIONS.md` (user decisions, authoritative), and the sections of `docs/WEB_MIGRATION_PLAN.md` named in your task, plus your chunk's entry in §4. The plan is the spec. Deviate only with a stated reason, and keep your scope to that chunk.
3. **Existing code first.** Read the code you build on, including earlier chunks in `src/rcj_sim/server/` and `web/`. Reuse their patterns and fixtures, and don't duplicate helpers.
4. **Keep the ImGui app working** until chunk X1: `uv run rcj-sim` must still start (`timeout 15 uv run rcj-sim`, then check stderr for tracebacks). Backend extractions keep re-exports for the old import paths.
5. **Verification before every commit:**
   - `uv run pytest -q` must be fully green. Put new tests under `tests/`; mark tests that take more than 10 s with `@pytest.mark.slow`.
   - If `web/` exists and you touched it: `npm --prefix web run check` (once that script exists).
   - UI chunks: take screenshots with the screenshot harness (once it exists, P0.8+), light and dark at DPR 2, into `/tmp/claude-1000/-home-mo-prj-hub/8fea90a0-2262-40ff-be43-9c497842968e/scratchpad/shots/<chunk-id>/`. Look at them with the Read tool and iterate at least twice on visual quality: alignment, spacing, hierarchy, the monochrome look, and nothing clipped or overlapping.
6. **Generated API types.** Never hand-edit or hand-merge `web/src/api/openapi.json` / `schema.d.ts`; rerun the generator.
7. **Commits.** Atomic Conventional Commits (`feat(server):`, `feat(web):`, `refactor(core):`, `test(...)`, ...) that reference the chunk issue `#N`. Every commit message ends with:
   ```
   Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
   ```
   (Use exactly this trailer, even if your environment suggests another one.)
   Never commit `.rcj/`, `runs/`, `datasets/`, `web/node_modules`, `web/dist`, `imgui.ini`, or `.cache/`.
8. **PR.** Push the branch and open a PR **into `ui-rework`** (never master): title `<type>(<scope>): <summary> (<chunk-id>)`. The body has: `Closes #N. Part of #10.`, a summary, a test-output tail, screenshot paths (UI chunks), deviations, and notes for later chunks. The body ends with the line `🤖 Generated with [Claude Code](https://claude.com/claude-code)`. **Do NOT merge the PR yourself**; the orchestrator reviews and merges it.
9. **Final report** (concise): PR URL, what was built, test results, deviations, and notes for later chunks. Don't claim anything you didn't verify; state clearly what is untested.
