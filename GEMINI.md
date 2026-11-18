# Project Guidelines (`rcj-maze-sim`)

## Overview
RoboCupJunior Rescue Maze 2027 3D PBR Simulator, Dual 160° Fisheye Rig & Node-Based OpenCV Vision Lab (`ModernGL` + `GLFW` + `imgui-bundle` + `opencv-python`).

## Good Git Practices
Always follow clean, disciplined Git practices in this repository:
1. **Never commit generated, cache, or IDE files:**
   - Keep `.cache/`, `__pycache__/`, `*.pyc`, `.venv/`, `.idea/`, and `imgui.ini` out of version control (enforced via `.gitignore`).
2. **Use Conventional Commits:**
   - Prefix commits with `feat(<scope>):`, `fix(<scope>):`, `chore:`, `refactor(<scope>):`, `docs:`, or `test(<scope>):`.
   - Keep commits small, atomic, and grouped by feature or fix rather than mixing unrelated changes.
3. **Link GitHub Issues:**
   - Reference relevant issue numbers (`#1`, `#2`, etc.) in commit messages and PR descriptions when working on roadmap items.
4. **Verify Before Committing:**
   - Run headless offscreen OpenGL/ImGui/OpenCV verification checks (`uv run python -c "..."` or `pytest` once added) after edits and before committing/pushing.
5. **Keep `master` Clean:**
   - Do not force-push `master` or commit broken/untested code.
