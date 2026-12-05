"""ERA — Evidence-grounded Relationship Assessment.

Public API surface. Import stable names from here rather than deep modules.
"""

from era.schema import (
    Assessment,
    Chat,
    Dimension,
    Evidence,
    IngestReport,
    Message,
    Modifier,
    RelationshipLabel,
    Score,
    Scorecard,
    Speaker,
    TheoryMapping,
)

__version__ = "1.0.0"

__all__ = [
    "Assessment",
    "Chat",
    "Dimension",
    "Evidence",
    "IngestReport",
    "Message",
    "Modifier",
    "RelationshipLabel",
    "Score",
    "Scorecard",
    "Speaker",
    "TheoryMapping",
    "__version__",
]
