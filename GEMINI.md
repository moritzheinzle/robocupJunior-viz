# Project Guidelines (`rcj-maze-sim`)

## Overview
RoboCupJunior Rescue Maze 2027 3D PBR Simulator, Dual 160° Fisheye Rig, OpenCV/ONNX Vision Studio & CM5 Deployment Platform (`FastAPI` + `ModernGL` + `React/Vite` + `OpenCV` + `PyTorch/ONNX`).
Full architecture, commands, and conventions: [CLAUDE.md](CLAUDE.md) and [docs/README.md](docs/README.md).

## Git & PR Workflow
Always follow clean, disciplined Git practices in this repository:
1. **Open an issue & start from an up-to-date `master`:**
   - Always open a GitHub issue (`gh issue create`) before implementing a new feature or bugfix, unless one already exists.
   - Fast-forward `master` (`git pull --ff-only origin master`) and create a scoped feature/fix branch (`feat/<slug>`, `fix/<slug>`, `chore/<slug>`, `docs/<slug>`).
   - Never commit directly to or force-push `master`.
2. **Keep generated, cache, and IDE files out of Git:**
   - Never commit `.cache/`, `__pycache__/`, `*.pyc`, `.venv/`, `.rcj/`, `runs/`, `datasets/`, `web/node_modules/`, `web/dist/`, `cm5/pipeline.hpp`, `.idea/`, or `.claude/`.
   - Never hand-edit `web/src/api/openapi.json` or `web/src/api/schema.d.ts` — regenerate them with `npm --prefix web run gen:api` after any server schema/route change.
3. **Use atomic Conventional Commits:**
   - Prefix commits with `feat(<scope>):`, `fix(<scope>):`, `perf(<scope>):`, `refactor(<scope>):`, `docs:`, `test(<scope>):`, or `chore:`.
   - Keep commits small, atomic, and grouped by logical change; reference GitHub issues (`#n`).
4. **Verify before committing & pushing:**
   - Python: `uvx ruff check --select E9,F63,F7,F82 src/ tests/` and `uv run pytest -q` (needs GL: EGL or GLFW).
   - Web: `npm --prefix web run check` (`tsc -b`, `oxlint`, `vitest run`) and `npm --prefix web run build` when verifying the bundled UI.
5. **Open a Pull Request to `master`:**
   - Push the branch (`git push -u origin <branch>`) and open a PR against `master` using `.github/pull_request_template.md`.
   - Link issues with `Closes #n` so GitHub auto-closes them on merge, and wait for CI (`Web check` + `Python check (non-GL)`) to pass.
   - Remove temporary worktrees and merged local branches after merging.
