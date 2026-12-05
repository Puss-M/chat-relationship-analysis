"""Development entry point for the ERA API.

Usage::

    python -m era.api.run                 # 127.0.0.1:8000
    python -m era.api.run --host 0.0.0.0 --port 9000

Equivalent to ``uvicorn era.api.app:app --reload``. Importing this module has
no side effects; the server only starts when :func:`run` is called or the file
is executed as a script.
"""

from __future__ import annotations

import argparse


def run(host: str = "127.0.0.1", port: int = 8000, reload: bool = False) -> None:
    """Start the uvicorn server for the ERA API."""
    import uvicorn

    uvicorn.run("era.api.app:app", host=host, port=port, reload=reload)


def main(argv: list[str] | None = None) -> None:
    """CLI wrapper around :func:`run`."""
    parser = argparse.ArgumentParser(description="Run the ERA API server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default 8000)")
    parser.add_argument("--reload", action="store_true", help="Auto-reload on code changes")
    args = parser.parse_args(argv)
    run(host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":  # pragma: no cover - script entry
    main()
