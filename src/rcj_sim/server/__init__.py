"""Web server package: engine thread hosting the GL context + ``AppContext``, and the FastAPI app.

Must never import ``imgui_bundle`` (directly or transitively); see ``tests/test_server_engine.py``.
"""

from __future__ import annotations
