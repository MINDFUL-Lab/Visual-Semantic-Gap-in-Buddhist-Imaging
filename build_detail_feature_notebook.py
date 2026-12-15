"""Build the reproducible detail-feature audit notebook."""

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parent
TARGET = ROOT / "detail_feature_extraction_benchmark.ipynb"

nb = nbf.v4.new_notebook()
nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "version": "3.12"},
}

cells = []
cells.append(
    nbf.v4.new_markdown_cell(
        """# Detail-preserving foundation-model features for BUDDA

## tl;dr

Run the full benchmark sequence in the README before opening this notebook. This notebook audits the original 224-pixel feature extraction, evaluates a six-view pipeline, and compares unsupervised alignment with the expert ontology. The central question is not whether a generic foundation model *fails*, but which visual representation and aggregation protocol best aligns with a new cultural-heritage ontology—and where that alignment breaks.

The feature cache is reusable: every upright global/local view and every tested descriptor is saved before clustering. This makes the clustering conclusions separable from encoder computation and supports later explainability work."""
    )
)
cells.append(
    nbf.v4.new_code_cell(
        """from pathlib import Path
import json
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import Image as DisplayImage, display
from PIL import Image, ImageOps

ROOT = Path.cwd()
DETAIL_ROOT = ROOT / 'encoded_features_detail'
OUTPUT = ROOT / 'outputs' / 'detail-feature-benchmark'
HIERARCHY_OUTPUT = ROOT / 'outputs' / 'hierarchy-consistency'
OUTPUT.mkdir(parents=True, exist_ok=True)
sns.set_theme(style='whitegrid', context='notebook')
print('Workspace:', ROOT)
print('Python:', sys.version.split()[0])"""
    )
)
cells.append(
    nbf.v4.new_markdown_cell(
        """## Context & Methods

### Key Assumptions

- The dataset itself is fixed. Evaluation uses only paths in the input manifest and the common available subset; arbitrary directory scans are prohibited.
- Expert labels are treated as an ontology to be aligned with, not as an unquestionable visual ground truth. Architecture, function, material, scale, viewpoint, and temple identity can define competing valid similarities.
- Three evaluations answer different questions. A flat four-cluster cut tests whether four natural visual groups recover the semantic parents. A ten-cluster cut tests the expert leaves. Ontology-aware coarsening aligns that same ten-cluster partition to leaves and then maps predicted leaves to parents, measuring whether errors stay inside expert branches.
- Encoder/checkpoint, input protocol, descriptor, aggregation, preprocessing, and clustering algorithm are all distinct experimental factors.
- Model/configuration selection is exploratory. The winning number must not be described as a confirmatory estimate from an untouched test set.

### Corrected extraction protocol

Each image is first made upright with `PIL.ImageOps.exif_transpose`. Six views are encoded at the checkpoint's chosen resolution: (1) the complete aspect-preserved image with neutral-mean padding, (2) a center square, and (3–6) four corner squares whose side is half the original short dimension. Per-view features are L2-normalized and retained. Cached aggregations are global-only, local mean, all-view mean, and concatenated global-plus-local.

This design avoids silently discarding the edges of the image while giving ornament and small architectural components a roughly 2× local detail scale. It is a controlled test-time representation protocol, not model fine-tuning."""
    )
)
cells.append(
    nbf.v4.new_code_cell(
        """# Hardware and cache provenance
import torch
rows = []
for metadata_path in sorted(DETAIL_ROOT.glob('*/metadata.json')):
    meta = json.loads(metadata_path.read_text(encoding='utf-8'))
    rows.append({
        'model': meta['model_name'], 'checkpoint': meta['checkpoint'],
        'input': meta['input_size'], 'device': meta['device'], 'amp': meta['amp'],
        'n': meta['feature_count'], 'gpu': meta.get('gpu')
    })
cache_table = pd.DataFrame(rows)
display(cache_table)
print('Runtime CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available(): print('Runtime GPU:', torch.cuda.get_device_name(0))"""
    )
)
cells.append(nbf.v4.new_markdown_cell("## Data"))
cells.append(
    nbf.v4.new_code_cell(
        """manifest = pd.read_csv(DETAIL_ROOT / 'manifest.csv', encoding='utf-8-sig')
available = manifest.query("status == 'available'").copy()
dims, orientations = [], []
for path in available['resolved_path']:
    with Image.open(path) as source:
        dims.append((source.width, source.height))
        orientations.append(int(source.getexif().get(274, 1)))
available[['width', 'height']] = dims
available['exif_orientation'] = orientations
available['short_side'] = available[['width', 'height']].min(axis=1)
available['aspect_ratio'] = available[['width', 'height']].max(axis=1) / available['short_side']
print(f"Manifest: {len(manifest)} images; available common raw subset: {len(available)} from {available.temple.nunique()} temples")
print(f"Missing raw files: {(manifest.status != 'available').sum()}")
print(f"Non-upright EXIF orientation: {(available.exif_orientation != 1).sum()} / {len(available)} = {(available.exif_orientation != 1).mean():.1%}")
display(available[['width','height','short_side','aspect_ratio']].describe(percentiles=[.25,.5,.75]).round(1))
display(available.groupby('label').size().rename('images').to_frame())"""
    )
)
cells.append(
    nbf.v4.new_code_cell(
        """# Approximate retained image area for the dominant 4:3 aspect ratio.
# CLIP: shortest side -> 224 then 224 square crop.
# DINOv2 legacy processor: shortest side -> 256 then 224 square crop.
# ResNet legacy weights: shortest side -> 232 then 224 square crop.
ratio = 4 / 3
retention = pd.DataFrame({
    'legacy transform': ['CLIP B/32 center crop', 'DINOv2 center crop', 'ResNet-50 center crop', 'SigLIP square warp'],
    'model input': ['224×224', '224×224', '224×224', '224×224'],
    'approx. content area retained': [1/ratio, (224/256)**2/ratio, (224/232)**2/ratio, 1.0],
    'main risk': ['edge loss', 'large edge loss', 'edge loss', 'aspect distortion']
})
retention['approx. content area retained'] = retention['approx. content area retained'].map(lambda value: f'{value:.0%}')
display(retention)"""
    )
)
cells.append(nbf.v4.new_markdown_cell("## Results"))
cells.append(
    nbf.v4.new_code_cell(
        """required = OUTPUT / 'best_by_candidate.csv'
if not required.exists():
    subprocess.run([sys.executable, 'benchmark_detail_features.py'], check=True)
summary = json.loads((OUTPUT / 'benchmark_summary.json').read_text())
best = pd.read_csv(OUTPUT / 'best_by_candidate.csv')
candidates = pd.read_csv(OUTPUT / 'feature_candidates.csv', encoding='utf-8-sig')
best = best.merge(candidates, on='candidate', how='left')
print(summary)
for k in [4, 10]:
    print(f'Best configurations at k={k}')
    display(best.query('k == @k').sort_values(['ari','nmi'], ascending=False)[
        ['candidate','ari','nmi','homogeneity','completeness','preprocessing','algorithm','dimension']
    ].head(12).round(3))"""
    )
)
cells.append(
    nbf.v4.new_code_cell(
        """display(DisplayImage(filename=str(OUTPUT / 'family_improvement.png')))
display(pd.read_csv(OUTPUT / 'family_improvement.csv').pivot_table(index=['family','k'], columns='protocol', values='ari').round(3))"""
    )
)
cells.append(
    nbf.v4.new_markdown_cell(
        """### AI clusters versus expert labels

ARI and NMI are permutation-invariant. The confusion matrices below reorder columns with the Hungarian algorithm only to make the visual comparison legible; that reordering does not alter any reported metric. The real-image montages apply EXIF rotation before display and annotate every sampled image with its expert label."""
    )
)
cells.append(
    nbf.v4.new_code_cell(
        """for k in [4, 10]:
    setup = json.loads((OUTPUT / f'best_k{k}_setup.json').read_text())
    print(f'k={k}:', setup)
    display(DisplayImage(filename=str(OUTPUT / f'best_k{k}_confusion.png')))
    display(DisplayImage(filename=str(OUTPUT / f'best_k{k}_image_montage.png')))"""
    )
)
cells.append(
    nbf.v4.new_markdown_cell(
        """### Flat parent discovery versus ontology-aware coarsening

The hierarchy is not supplied to the encoder or clustering objective. The flat $k=4$ result asks whether four parent-like density modes emerge naturally. The coarsened result uses the same $k=10$ partition, aligns its cluster IDs one-to-one with the ten leaves for evaluation, and maps those predicted leaves through the declared parent ontology. This gives partial semantic credit to within-parent leaf errors but remains post-hoc evaluation, not ontology-guided learning."""
    )
)
cells.append(
    nbf.v4.new_code_cell(
        """hierarchy = pd.read_csv(HIERARCHY_OUTPUT / 'protocol_metrics_with_intervals.csv')
focus = [
    'uniform_parent_selected_k4__flat_parent4',
    'uniform_leaf_selected_k10__coarsened_parent4',
    'role_parent_selected_k4__flat_parent4',
    'role_leaf_selected_k10__coarsened_parent4',
]
display(hierarchy.set_index('protocol').loc[focus, [
    'evaluation','ari','accuracy','balanced_accuracy','macro_f1',
    'recall_1','recall_2','recall_3','recall_4',
    'ari_ci_low','ari_ci_high'
]].round(3))
display(DisplayImage(filename=str(ROOT / 'outputs' / 'diagnostics' / 'hierarchy_evaluation_comparison.png')))"""
    )
)
cells.append(
    nbf.v4.new_markdown_cell(
        """### General visual-query protocol for DINO

DINO has no text encoder, so phrases such as “temple entrance” are not passed to the model. A query is constructed in feature space. Four useful forms are kept distinct:

1. **Image exemplar:** use the normalized cached descriptor of one chosen photograph.
2. **Expert visual prototype:** average normalized descriptors from a declared set of expert-selected exemplars, then renormalize.
3. **Unsupervised prototype:** average descriptors belonging to one fitted cluster; centroid-nearest photographs explain what that cluster represents.
4. **Local-detail query:** use one of the cached corner/center view descriptors, or a patch-token descriptor, to retrieve images with similar ornament, roof, mural, statue, gateway, or structural detail.

For every form, retrieval ranks candidates by cosine similarity. The exemplar indices, descriptor name, view name, normalization, and whether the query was expert-selected must be saved. The example below is runnable and does not use labels to rank the neighbors."""
    )
)
cells.append(
    nbf.v4.new_code_cell(
        """# Reproducible DINOv2 visual-query example using the saved feature cache.
dino_cache = np.load(DETAIL_ROOT / 'dinov2_base_detail518' / 'features_detail.npz', allow_pickle=False)
features = dino_cache['cls_patchmean__view_mean_features'].astype('float32')
features /= np.linalg.norm(features, axis=1, keepdims=True).clip(min=1e-12)

query_row = 0                         # record this row/source_index in an audit
query = features[query_row]           # single-image exemplar query
scores = features @ query             # cosine similarity because both are normalized
ranked = np.argsort(-scores, kind="stable")
nearest = ranked[ranked != query_row][:10]
visual_query_results = pd.DataFrame({
    'rank': np.arange(1, len(nearest) + 1),
    'source_index': dino_cache['source_index'][nearest],
    'similarity': scores[nearest],
    'expert_label_for_audit_only': dino_cache['label'][nearest],
    'filepath': dino_cache['filepath'][nearest],
})
display(visual_query_results)

# Expert or cluster prototype template (declare selected_rows before use):
# prototype = features[selected_rows].mean(axis=0)
# prototype /= np.linalg.norm(prototype).clip(min=1e-12)
# prototype_scores = features @ prototype"""
    )
)
cells.append(
    nbf.v4.new_markdown_cell(
        """## Explainability: what changed, and why might it help?

The comparisons below separate claims supported directly by this experiment from mechanistic interpretations based on model design.

1. **Orientation correction is a verified input fix.** A non-upright EXIF tag occurs in a substantial portion of the available subset. Encoding stored pixels without transposition creates an avoidable domain shift. Any improvement after correction is not evidence of a better model alone.
2. **Global and local views expose different evidence.** Global padded views retain layout and relationships among structures; local crops magnify ornament, statues, murals, roof details, and small symbolic items. If global-plus-local or view-mean features win, the result supports a multi-scale evidence interpretation. If global-only wins, local views are adding nuisance texture or viewpoint-specific detail.
3. **Patch size controls spatial sampling.** At 224 pixels, CLIP B/32 produces a 7×7 patch grid while B/16 produces 14×14 patches. The latter offers four times as many spatial tokens, but its text-aligned pretraining can still prioritize broad captionable semantics over subtle architectural function.
4. **SigLIP 384 is a native higher-resolution checkpoint.** Its 24×24 patch grid samples more detail than the 14×14 grid at 224 without relying only on positional interpolation. Its sigmoid image-text objective changes training efficiency; it does not guarantee cultural-domain alignment.
5. **DINOv2 is especially relevant to visual structure.** It is self-supervised on a curated image corpus and exposes spatial patch tokens. The descriptor tested here mirrors the official DINOv2 linear-evaluation recipe: concatenate the final four class tokens with the mean final-layer patch token. This can retain both global identity and distributed local evidence.
6. **Register tokens target feature-map artifacts.** The register variant is motivated by high-norm patch artifacts in vision transformers and may yield cleaner spatial features. An observed gain is evidence for this dataset/configuration—not proof that registers always help cultural heritage.
7. **ResNet-50 remains a useful control.** Its convolutional inductive bias can preserve texture/local patterns, but 384-pixel inference is outside its standard 224 training recipe. It is therefore reported as an ablation, not silently treated as a native checkpoint.

Primary sources: [CLIP](https://arxiv.org/abs/2103.00020), [SigLIP](https://arxiv.org/abs/2303.15343), [DINOv2](https://arxiv.org/abs/2304.07193), [Vision Transformers Need Registers](https://openreview.net/forum?id=2dnO3LLiJ1), and the [official DINOv2 four-layer plus patch-mean classifier](https://github.com/facebookresearch/dinov2/blob/main/dinov2/hub/classifiers.py). A more complex future direction for dense low-resolution features is [FeatSharp](https://proceedings.mlr.press/v267/ranzinger25a.html); it should be a later ablation, not mixed into the core benchmark without control."""
    )
)
cells.append(
    nbf.v4.new_code_cell(
        """# Diagnose aggregation choice within each model/descriptor.
detail = best.query("protocol == 'detail'").copy()
aggregation_view = detail.pivot_table(
    index=['model_variant','descriptor','aggregation'], columns='k', values='ari', aggfunc='max'
).reset_index().sort_values(10, ascending=False)
display(aggregation_view.head(30).round(3))

probe_path = OUTPUT / 'grouped_probe_summary.csv'
if probe_path.exists():
    probes = pd.read_csv(probe_path)
    print('Temple-held-out diagnostic probes (not used to choose the unsupervised winner)')
    display(probes.sort_values(['balanced_accuracy','macro_f1'], ascending=False).head(20).round(3))"""
    )
)
cells.append(nbf.v4.new_markdown_cell("## Takeaways"))
cells.append(
    nbf.v4.new_code_cell(
        """legacy = best.query("protocol == 'legacy'")
detail = best.query("protocol == 'detail'")
for k in [4, 10]:
    old = legacy.query('k == @k').sort_values('ari', ascending=False).iloc[0]
    new = detail.query('k == @k').sort_values('ari', ascending=False).iloc[0]
    print(f'k={k}: legacy best ARI={old.ari:.3f}; detail-aware best ARI={new.ari:.3f}; delta={new.ari-old.ari:+.3f}')
    print('  selected:', new.candidate, '|', new.preprocessing, '+', new.algorithm)
print('The selected configurations are exploratory. Measure transfer separately on held-out temples.')"""
    )
)
cells.append(
    nbf.v4.new_markdown_cell(
        """### Interpretation

- Interpret scores on the intersection of the caches. Check whether missing sites or classes change that population.
- The parameter sweep selects configurations using the expert labels. Report the whole grid and evaluate transfer separately.
- Compare tree cuts on the same representation. Examine all four parent recalls and balanced accuracy alongside ARI to see whether large classes dominate.
- Evaluate nearest neighbors and cluster exemplars with a domain expert. Similarity can reflect viewpoint, site, visible objects, or architecture."""
    )
)

nb["cells"] = cells
nbf.write(nb, TARGET)
print(TARGET)
