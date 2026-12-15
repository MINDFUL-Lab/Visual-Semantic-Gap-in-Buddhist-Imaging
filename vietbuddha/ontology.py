"""Canonical ontology definitions for every BUDDA experiment.

The semantic parent ontology used by the paper and the incompatible historical
four-way consolidation are deliberately named separately.  Experiment outputs
must record which target definition they use.
"""

from __future__ import annotations

import numpy as np


LEAF_LABEL_NAMES = {
    1: "Entrances",
    2: "Vihara",
    3: "Stupas",
    4: "Shrines",
    5: "OtherHalls",
    6: "FuneraryMonuments",
    7: "Statues",
    9: "MuralsAndPictures",
    10: "OtherSymbolicItems",
    11: "Layout",
}

SEMANTIC_PARENT_MAP = {
    1: 1,
    11: 1,
    2: 2,
    5: 2,
    3: 3,
    4: 3,
    6: 3,
    7: 4,
    9: 4,
    10: 4,
}

SEMANTIC_PARENT_NAMES = {
    1: "Spatial organization",
    2: "Sacred buildings and halls",
    3: "Monuments and ritual structures",
    4: "Representational and symbolic",
}

# Reproduction-only target from the original exploratory notebook.  It is not
# the semantic hierarchy displayed in the paper.
HISTORICAL_GROUP4_MAP = {
    2: 1,
    7: 1,
    1: 2,
    3: 2,
    4: 2,
    5: 2,
    11: 2,
    6: 3,
    10: 3,
    9: 4,
}


def map_leaf_labels(labels: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    """Map integer leaf labels and fail loudly on an unknown ontology value."""
    missing = sorted(set(map(int, np.unique(labels))) - set(mapping))
    if missing:
        raise ValueError(f"Ontology mapping is missing leaf labels: {missing}")
    return np.asarray([mapping[int(label)] for label in labels], dtype=np.int64)


if set(LEAF_LABEL_NAMES) != set(SEMANTIC_PARENT_MAP):
    raise RuntimeError("Semantic parent ontology must cover every declared leaf label")
if set(LEAF_LABEL_NAMES) != set(HISTORICAL_GROUP4_MAP):
    raise RuntimeError("Historical reproduction mapping must cover every declared leaf label")
