"""Web server package: engine thread hosting the GL context + ``AppContext``, and the FastAPI app.

Must never import ``legacy_bundle`` (directly or transitively); see ``tests/test_server_engine.py``.
"""

from __future__ import annotations
