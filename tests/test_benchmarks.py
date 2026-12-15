"""Test the scientific routines on generated inputs, without model downloads."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import adjusted_rand_score

from vietbuddha.benchmarks.common import (
    align_clusters,
    align_features,
    cluster_labels,
    evaluation_splits,
    temple_resamples,
    transform_features,
)
from vietbuddha.benchmarks.foundation import _cached_text_features, prompt_table, zero_shot_text_features
from vietbuddha.benchmarks.roles import view_weights
from vietbuddha.features.common import resolve_manifest
from vietbuddha.features.detail import VIEW_NAMES, aggregate_views
from vietbuddha.ontology import (
    HISTORICAL_GROUP4_MAP,
    LEAF_LABEL_NAMES,
    SEMANTIC_PARENT_MAP,
    map_leaf_labels,
)


class BenchmarkChecks(unittest.TestCase):
    def test_manifest_resolves_files_and_rejects_ambiguous_names(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "site").mkdir()
            Image.new("RGB", (12, 8)).save(root / "site" / "photo.jpg")
            book = root / "input.xlsx"
            entries = pd.DataFrame({
                "filepath": [r"site\group\photo.jpg", "site/group/missing.jpg"],
                "label": [1, 2],
            })
            entries.to_excel(book, index=False)
            result = resolve_manifest(book, root, root / "cache")
            self.assertEqual(result.status.tolist(), ["available", "missing"])
            self.assertEqual(result.filepath.iloc[0], "site/group/photo.jpg")
            entries.loc[1, "filepath"] = "site/other/photo.jpg"
            entries.to_excel(book, index=False)
            with self.assertRaisesRegex(ValueError, "unique within"):
                resolve_manifest(book, root, root / "cache")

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

    def test_cache_alignment_is_by_path(self):
        with TemporaryDirectory() as folder:
            manifest = Path(folder) / "manifest.csv"
            rows = pd.DataFrame({"source_index": [2, 0, 1], "filepath": ["c", "a", "b"]})
            rows.to_csv(manifest, index=False)
            array = {"filepath": np.array(["c", "a"]), "features": np.array([[3], [1]])}
            aligned, features = align_features(manifest, {"encoder": (array, "features")})
            self.assertEqual(aligned.filepath.tolist(), ["a", "c"])
            np.testing.assert_array_equal(features["encoder"], [[1], [3]])
            array["filepath"] = np.array(["a", "a"])
            with self.assertRaises(ValueError):
                align_features(manifest, {"encoder": (array, "features")})

    def test_text_cache_requires_matching_queries(self):
        prompts = prompt_table()
        inventory = {
            "label": prompts.leaf_id.to_numpy(),
            "language": prompts.language.to_numpy(dtype=str),
            "prompt": prompts.query_text.to_numpy(dtype=str),
        }
        with TemporaryDirectory() as folder:
            path = Path(folder) / "synthetic" / "text_prompt_features.npz"
            path.parent.mkdir()
            features = np.ones((len(prompts), 8), dtype=np.float32)
            np.savez(path, **inventory, features=features)
            saved, _, _ = zero_shot_text_features("synthetic", Path(folder), expected_dim=8)
            np.testing.assert_array_equal(saved, features)
            self.assertIsNone(_cached_text_features(path, inventory, 9))
            inventory["prompt"][0] = "changed"
            self.assertIsNone(_cached_text_features(path, inventory, 8))

    def test_whole_temples_held_out_and_resampled(self):
        temples = np.repeat(["site_a", "site_b", "site_c"], 4)
        labels = np.tile([1, 2, 3, 4], 3)
        folds = evaluation_splits(labels, temples)["leave_one_temple_out"]
        self.assertEqual(len(folds), 3)
        for train, test in folds:
            self.assertEqual(len(set(temples[test])), 1)
            self.assertTrue(set(temples[train]).isdisjoint(temples[test]))
        for indices in temple_resamples(temples, np.random.default_rng(42), 10):
            self.assertEqual(len(indices), len(labels))
            for group in indices.reshape(-1, 4):
                np.testing.assert_array_equal(group, np.flatnonzero(temples == temples[group[0]]))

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
