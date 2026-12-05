"""Default parser registration.

Importing this module and calling :func:`load_default_parsers` registers every
built-in parser. Registration is idempotent: calling it more than once (or
re-importing) is safe because an already-registered format is tolerated.
"""

from __future__ import annotations

from era.ingest.base import ParseError, register
from era.ingest.parsers.generic import GenericPipeParser
from era.ingest.parsers.qq import QQParser
from era.ingest.parsers.wechat import WeChatParser
from era.ingest.parsers.whatsapp import WhatsAppParser

_PARSER_CLASSES = (WeChatParser, QQParser, WhatsAppParser, GenericPipeParser)
_LOADED = False


def load_default_parsers() -> None:
    """Register all built-in parsers. Safe to call repeatedly."""
    global _LOADED
    if _LOADED:
        return
    for parser_cls in _PARSER_CLASSES:
        try:
            register(parser_cls())
        except (ValueError, KeyError):
            # Already registered (e.g. by a prior import or a test harness).
            continue
    _LOADED = True


__all__ = ["ParseError", "load_default_parsers"]
