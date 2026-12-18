"""
{{SLUG}} — {{TITLE}} ({{YEAR}})

Reference: {{ARXIV}}
"""

from .config import Config, get_config, CONFIGS
from .model import {{MODEL_CLASS}, build_model

__version__ = "0.1.0"
__all__ = [
    "Config",
    "get_config",
    "CONFIGS",
    "{{MODEL_CLASS}}",
    "build_model",
]

# Paper metadata (populated from paper.yaml)
PAPER_METADATA = {
    "title": "{{TITLE}}",
    "authors": {{AUTHORS}},
    "year": {{YEAR}},
    "venue": "{{VENUE}}",
    "arxiv": "{{ARXIV}}",
    "pivotal_shift": "{{PIVOTAL_SHIFT}}",
    "keywords": {{KEYWORDS}},
}