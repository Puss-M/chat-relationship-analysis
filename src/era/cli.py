"""Command-line interface: ``era analyse FILE`` / ``era formats`` / ``era bench``.

Exit codes
----------
0 success, 1 handled error (bad input / parse failure), 2 usage error.
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from era import __version__
from era.ingest.base import ParseError
from era.pipeline import analyse_file, analyse_text
from era.report.render import render

if TYPE_CHECKING:
    from era.schema import Assessment


def _force_utf8_stdio() -> None:
    """Make stdout/stderr UTF-8 so non-ASCII reports never crash a legacy
    Windows console (cp1252/cp936). No-op where already UTF-8 or unsupported."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            # Detached/closed stream or an encoding that cannot be changed.
            with contextlib.suppress(ValueError, OSError):
                reconfigure(encoding="utf-8", errors="replace")


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="era",
        description="Evidence-grounded relationship assessment for 1:1 chat exports.",
    )
    p.add_argument("--version", action="version", version=f"era {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    an = sub.add_parser("analyse", aliases=["analyze"], help="Analyse a chat export file")
    an.add_argument("path", help="Path to the chat export (.txt)")
    an.add_argument("-f", "--format", dest="fmt", default=None,
                    help="Force parser format (wechat/qq/whatsapp/generic); default auto")
    an.add_argument("-o", "--output", default=None, help="Write report to this file")
    an.add_argument("--report", default="markdown", choices=["markdown", "md", "text", "json"],
                    help="Report format (default: markdown)")
    an.add_argument("--json", action="store_true", help="Shortcut for --report json")
    an.add_argument(
        "--llm",
        action="store_true",
        help=(
            "Add the optional LLM narration/override pass (needs ERA_LLM_PROVIDER and "
            "ERA_LLM_API_KEY). WARNING: sends the transcript text to the configured "
            "provider; only use on data you are allowed to upload."
        ),
    )

    sub.add_parser("formats", help="List supported import formats")
    sub.add_parser("doctor", help="Check environment and run a self-test")

    st = sub.add_parser("stdin", help="Read transcript from stdin")
    st.add_argument("-f", "--format", dest="fmt", default=None)
    st.add_argument("--report", default="text", choices=["markdown", "md", "text", "json"])
    return p


def _cmd_analyse(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if not path.exists():
        print(f"error: file not found: {path}", file=sys.stderr)
        return 1
    try:
        if getattr(args, "llm", False):
            assessment = _analyse_with_llm(str(path), fmt=args.fmt)
        else:
            assessment = analyse_file(str(path), fmt=args.fmt)
    except ParseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    fmt = "json" if args.json else args.report
    out = render(assessment, fmt)
    if args.output:
        Path(args.output).write_text(out, encoding="utf-8")
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        print(out)
    return 0


def _analyse_with_llm(path: str, *, fmt: str | None) -> Assessment:
    """Run the deterministic pipeline, then the optional LLM pass.

    Unconfigured is not an error: ``from_env()`` returns ``None``, the
    enrichment pass is skipped, and the user gets the deterministic result. The
    metadata status is printed to stderr so the user can see that nothing was
    silently overridden.
    """
    from era.llm import analyse_with_llm
    from era.llm.providers import from_env

    text = Path(path).read_text(encoding="utf-8", errors="replace")
    client = from_env()
    if client is None:
        print(
            "note: --llm given but ERA_LLM_PROVIDER/ERA_LLM_API_KEY are unset; "
            "returning the deterministic assessment.",
            file=sys.stderr,
        )
    assessment, meta = analyse_with_llm(text, client, fmt=fmt)
    print(f"llm status: {meta.get('status', 'unknown')}", file=sys.stderr)
    return assessment


def _cmd_formats() -> int:
    from era.ingest.registry import load_default_parsers

    load_default_parsers()
    from era.ingest.base import available

    for fmt, desc in available().items():
        print(f"{fmt:<12} {desc}")
    return 0


def _cmd_stdin(args: argparse.Namespace) -> int:
    text = sys.stdin.read()
    try:
        assessment = analyse_text(text, fmt=args.fmt, source="<stdin>")
    except ParseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(render(assessment, args.report))
    return 0


def _cmd_doctor() -> int:
    from era.pipeline import analyse_text

    sample = (
        "2026-01-01 10:00:00 甲\n你好\n\n2026-01-01 10:01:00 我\n你好呀\n\n"
        "2026-01-01 10:02:00 甲\n今天一起吃饭吗\n\n2026-01-01 10:03:00 我\n好啊\n"
    )
    try:
        a = analyse_text(sample, source="<selftest>")
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"OK  version={__version__}  label={a.label.value}  conf={a.overall_confidence:.0%}")
    return 0


def main(argv: list[str] | None = None) -> int:
    _force_utf8_stdio()
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.cmd in ("analyse", "analyze"):
        return _cmd_analyse(args)
    if args.cmd == "formats":
        return _cmd_formats()
    if args.cmd == "stdin":
        return _cmd_stdin(args)
    if args.cmd == "doctor":
        return _cmd_doctor()
    parser.print_help()
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
