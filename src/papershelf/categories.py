"""The arXiv categories the model tells apart, with the names arXiv gives them.

Nine fields around computing that overlap on purpose, and one far from the rest. arXiv has about
150 categories. The model knows only these ten.
"""

from __future__ import annotations

from typing import Final

CATEGORIES: Final[dict[str, str]] = {
    "cs.AI": "Artificial Intelligence",
    "cs.CL": "Computation and Language",
    "cs.CR": "Cryptography and Security",
    "cs.CV": "Computer Vision and Pattern Recognition",
    "cs.DB": "Databases",
    "cs.LG": "Machine Learning",
    "cs.RO": "Robotics",
    "cs.SE": "Software Engineering",
    "quant-ph": "Quantum Physics",
    "stat.ML": "Machine Learning (Statistics)",
}
