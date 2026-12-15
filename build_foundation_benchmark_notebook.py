from pathlib import Path

import nbformat as nbf


nb = nbf.v4.new_notebook()
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}
nb["cells"] = [
    nbf.v4.new_markdown_cell(
        """# Foundation-model benchmark for the BUDDA architectural ontology

**Objective.** Test whether expert functional labels are recoverable as natural visual clusters, and separate that question from whether the labels are linearly or locally decodable from pretrained features.

This benchmark adds multiple encoders, multiple clustering methods, natural-$k$ diagnostics, leave-one-temple-out probes, and bilingual zero-shot classification. Run the extraction and foundation benchmark commands in the README first. Results apply only to the rows shared by all four feature caches."""
    ),
    nbf.v4.new_code_cell(
        """from pathlib import Path
import json
import pandas as pd
from IPython.display import Image, display
from run_foundation_benchmark import load_common_features
from visualize_best_clusters import MODEL_DISPLAY, build_visualizations

FEATURE_ROOT = Path('encoded_features')
OUTPUT = Path('outputs/foundation-benchmark')
MODELS = [
    'openai_clip_vit_b32',
    'siglip_base_patch16_224',
    'dinov2_base',
    'resnet50_imagenet1k_v2',
]
assert (FEATURE_ROOT / 'manifest.csv').exists(), 'Run extract_multimodel_features.py first.'"""
    ),
    nbf.v4.new_markdown_cell("## 1. Validate analysis scope and feature-cache provenance"),
    nbf.v4.new_code_cell(
        """manifest_all = pd.read_csv(FEATURE_ROOT / 'manifest.csv', encoding='utf-8-sig')
cache_metadata = {
    model: json.loads((FEATURE_ROOT / model / 'metadata.json').read_text(encoding='utf-8'))
    for model in MODELS
}
scope = pd.DataFrame({
    'manifest_rows': [len(manifest_all)],
    'available_raw_images': [(manifest_all.status == 'available').sum()],
    'missing_raw_images': [(manifest_all.status != 'available').sum()],
    'temples_in_manifest': [manifest_all.temple.nunique()],
})
display(scope)
display(pd.DataFrame(cache_metadata).T[['checkpoint', 'feature_count', 'feature_dim', 'features_normalized', 'device']])
if scope.loc[0, 'missing_raw_images']:
    print('WARNING: Missing raw images. Inspect the common subset below before interpreting scores.')"""
    ),
    nbf.v4.new_markdown_cell("## 2. Load the completed reproducible benchmark"),
    nbf.v4.new_code_cell(
        """manifest, _ = load_common_features(FEATURE_ROOT, MODELS)
clustering = pd.read_csv(OUTPUT / 'clustering_benchmark.csv', encoding='utf-8-sig')
natural_k = pd.read_csv(OUTPUT / 'natural_k_benchmark.csv', encoding='utf-8-sig')
probes = pd.read_csv(OUTPUT / 'grouped_probe_summary.csv', encoding='utf-8-sig')
probe_folds = pd.read_csv(OUTPUT / 'grouped_probe_folds.csv', encoding='utf-8-sig')
zero_shot = pd.read_csv(OUTPUT / 'zero_shot_bilingual.csv', encoding='utf-8-sig')
prompt_inventory = pd.read_csv(OUTPUT / 'zero_shot_prompts.csv', encoding='utf-8-sig')
print(f'Common benchmark subset: {len(manifest)} images, {manifest.temple.nunique()} temples, {manifest.label.nunique()} labels')"""
    ),
    nbf.v4.new_markdown_cell("## 3. Clustering agreement with the expert ontology"),
    nbf.v4.new_code_cell(
        """best_clustering = (
    clustering.sort_values('ari', ascending=False)
    .groupby(['encoder', 'k'], as_index=False).first()
)
display(best_clustering[['encoder', 'k', 'target_definition', 'preprocessing', 'algorithm', 'ari', 'nmi', 'silhouette']])
display(Image(filename=str(OUTPUT / 'best_clustering_ari.png')))"""
    ),
    nbf.v4.new_markdown_cell(
        """### 3.1 What do the best AI clusters contain?

Each encoder is projected independently with UMAP. Within an encoder, the expert-label and AI-cluster panels use identical coordinates. AI cluster IDs are aligned to expert labels only for color and interpretation; ARI remains permutation-invariant and is computed in the original feature space."""
    ),
    nbf.v4.new_code_cell(
        """VISUAL_OUTPUT = OUTPUT / 'cluster-visualizations'
best_visual_setups, best_assignments, cluster_target_diagnostics = build_visualizations(
    FEATURE_ROOT, OUTPUT, VISUAL_OUTPUT, MODELS
)
display(best_visual_setups[['encoder', 'preprocessing', 'algorithm', 'ari', 'nmi', 'silhouette']])
display(Image(filename=str(VISUAL_OUTPUT / 'all_encoders_labels_vs_best_clusters.png'), width=1200))"""
    ),
    nbf.v4.new_markdown_cell("### 3.2 Class mixing after optimal cluster alignment"),
    nbf.v4.new_code_cell(
        """for model in MODELS:
    print(MODEL_DISPLAY[model])
    display(Image(filename=str(VISUAL_OUTPUT / f'{model}_aligned_confusion.png'), width=780))"""
    ),
    nbf.v4.new_markdown_cell(
        """### 3.3 Do clusters track temple identity rather than function?

This comparison uses adjusted mutual information so the different numbers of functional classes and temples do not receive a free advantage from chance agreement."""
    ),
    nbf.v4.new_code_cell(
        """display(cluster_target_diagnostics.sort_values(['encoder', 'target']))
display(Image(filename=str(VISUAL_OUTPUT / 'clusters_function_vs_temple.png'), width=850))"""
    ),
    nbf.v4.new_markdown_cell(
        """### 3.4 Representative images reveal what drives a cluster

The panel below shows three images nearest each DINOv2 cluster centroid. Equivalent panels for CLIP, SigLIP, and ResNet-50 are saved beside it. Border color indicates the expert class assigned to the AI cluster by Hungarian alignment; each image title gives its actual expert label."""
    ),
    nbf.v4.new_code_cell(
        """display(Image(filename=str(VISUAL_OUTPUT / 'dinov2_base_cluster_exemplars.png'), width=900))
pd.DataFrame({
    'encoder': MODELS,
    'exemplar_panel': [str(VISUAL_OUTPUT / f'{model}_cluster_exemplars.png') for model in MODELS],
})"""
    ),
    nbf.v4.new_markdown_cell("## 4. Does the visual structure naturally select $k=10$?"),
    nbf.v4.new_code_cell(
        """natural_k_choices = pd.concat([
    natural_k.loc[natural_k.groupby(['encoder', 'algorithm']).silhouette.idxmax(),
                  ['encoder', 'algorithm', 'k', 'silhouette']].assign(criterion='max silhouette'),
    natural_k.loc[natural_k.groupby(['encoder', 'algorithm']).davies_bouldin.idxmin(),
                  ['encoder', 'algorithm', 'k', 'silhouette']].assign(criterion='min Davies-Bouldin'),
]).sort_values(['encoder', 'algorithm', 'criterion'])
display(natural_k_choices)
display(Image(filename=str(OUTPUT / 'natural_k_silhouette.png')))
hdbscan = pd.read_csv(OUTPUT / 'hdbscan_benchmark.csv')
display(hdbscan.sort_values('ari_including_noise', ascending=False))"""
    ),
    nbf.v4.new_markdown_cell("## 5. Leave-one-temple-out representation probes"),
    nbf.v4.new_code_cell(
        """display(probes.sort_values('balanced_accuracy', ascending=False))
display(Image(filename=str(OUTPUT / 'grouped_probe_balanced_accuracy.png')))
display(probe_folds.sort_values('balanced_accuracy').head(15))
probe_per_class = pd.read_csv(OUTPUT / 'grouped_probe_per_class.csv')
display(probe_per_class.sort_values(['encoder', 'classifier', 'recall']))"""
    ),
    nbf.v4.new_markdown_cell(
        """## 6. Text queries and visual queries

CLIP and SigLIP accept text queries. For each class and language, two exact templates are encoded, individually L2-normalized, averaged, and normalized again. Classification uses maximum cosine similarity; the bilingual condition averages all four class-query vectors. The prompts are fixed before evaluation and the complete table is exported, so this diagnostic is auditable rather than a hidden prompt search.

DINOv2 is vision-only, so it does **not** receive a sentence prompt. Its general query is a vector made from (a) one exemplar image, (b) an average of expert-selected exemplar vectors, (c) an unsupervised cluster centroid, or (d) a local crop/patch descriptor. Retrieval is the same cosine-ranking operation over cached vectors. These DINO visual-query examples are retrieval/XAI tools and are separate from the k-means/agglomerative clustering scores."""
    ),
    nbf.v4.new_code_cell(
        """display(prompt_inventory.sort_values(['leaf_id', 'language', 'template_index']))
display(zero_shot.sort_values('balanced_accuracy', ascending=False))
print('Prompt rows:', len(prompt_inventory), '| English:', (prompt_inventory.language == 'en').sum(), '| Vietnamese:', (prompt_inventory.language == 'vi').sum())"""
    ),
    nbf.v4.new_markdown_cell(
        """## Interpretation guardrails

- Weak clustering agreement does not establish that foundation models generally fail; it establishes the result for the tested encoder, preprocessing, and clustering combinations.
- Stronger grouped-probe performance than clustering agreement means the ontology is decodable but not organized as compact unsupervised clusters.
- Leave-one-temple-out evaluation reduces leakage from temple-specific appearance.
- Every $k=4$ row in this reproduction notebook uses the incompatible inherited historical consolidation and is explicitly marked `historical_group4_reproduction_only`. The detail benchmark uses the semantic parent mapping instead.
- The Vietnamese prompt translations are provisional and should be checked by an architectural-domain expert before publication.
- If missing images become available, rerun both extractors and every dependent benchmark before opening the notebooks again."""
    ),
]

target = Path(__file__).with_name("foundation_model_benchmark.ipynb")
nbf.write(nb, target)
print(target.resolve())
