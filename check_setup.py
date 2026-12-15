"""Offline checks on generated inputs. No photographs, files or model downloads needed."""

import unittest

import numpy as np
from sklearn.metrics import adjusted_rand_score

from benchmark_hierarchy_consistency import align_clusters
from benchmark_role_weight_fusion import view_weights
from extract_detail_features import VIEW_NAMES, aggregate_views
from ontology import (
    HISTORICAL_GROUP4_MAP,
    LEAF_LABEL_NAMES,
    SEMANTIC_PARENT_MAP,
    map_leaf_labels,
)
from run_foundation_benchmark import cluster_labels, prompt_table, transform_features


class BenchmarkChecks(unittest.TestCase):
    def test_ontology_and_prompts(self):
        leaves = set(LEAF_LABEL_NAMES)
        for mapping in (SEMANTIC_PARENT_MAP, HISTORICAL_GROUP4_MAP):
            self.assertEqual(set(mapping), leaves)
            self.assertEqual(set(mapping.values()), {1, 2, 3, 4})
        self.assertNotEqual(SEMANTIC_PARENT_MAP, HISTORICAL_GROUP4_MAP)
        prompts = prompt_table()
        self.assertEqual(set(prompts.leaf_id), leaves)
        self.assertEqual(set(prompts.language), {"en", "vi"})
        self.assertFalse(prompts.duplicated(["leaf_id", "language", "template_index"]).any())
        self.assertEqual(len(prompts), 4 * len(leaves))
        self.assertTrue((prompts.groupby(["leaf_id", "language"]).size() == 2).all())

    def test_global_local_features(self):
        views = np.random.default_rng(42).normal(size=(3, len(VIEW_NAMES), 16))
        features = aggregate_views(views)
        self.assertEqual(features["global_local_features"].shape, (3, 32))
        for values in features.values():
            np.testing.assert_allclose(np.linalg.norm(values, axis=-1), 1, atol=1e-6)
        np.testing.assert_allclose(view_weights(0.6, 0.25), [0.6, 0.1] + [0.075] * 4)

    def test_leaf_alignment_and_coarsening(self):
        # Clearly separated synthetic groups with the same IDs as the ontology.
        labels = np.repeat(sorted(LEAF_LABEL_NAMES), 5)
        vectors = np.repeat(np.eye(len(LEAF_LABEL_NAMES)), 5, axis=0)
        vectors += np.random.default_rng(42).normal(0, 0.001, vectors.shape)
        ids = cluster_labels(transform_features(vectors, "l2"), "agglomerative_cosine", 10)
        self.assertEqual(adjusted_rand_score(labels, ids), 1.0)
        aligned = align_clusters(labels, ids)
        np.testing.assert_array_equal(aligned, labels)
        # One within-branch and one cross-branch error.
        aligned[:2] = [11, 7]
        actual = map_leaf_labels(labels, SEMANTIC_PARENT_MAP)
        predicted = map_leaf_labels(aligned, SEMANTIC_PARENT_MAP)
        self.assertEqual(np.count_nonzero(actual != predicted), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
