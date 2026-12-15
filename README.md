# VietBuddha · Visual and semantic structure in Theravāda temple photographs

Do images that look alike also share an architectural function? This repository studies photographs from Theravāda temples in Ho Chi Minh City. It compares image clusters with expert labels, examines which mistakes stay in the same branch of the ontology, and measures how well classifiers transfer to unseen temples.

**This is a code-only release.** The source photographs, row-level manifest, workbooks, feature caches, experiment outputs and manuscript are private. Anyone can run the [offline checks](#1-install-and-check-the-environment). Reproducing the study requires separate access to the original inputs. The notebooks on GitHub have their outputs cleared.

## Choose a workflow

| Goal | Start here | Required inputs |
| --- | --- | --- |
| Verify the software locally | [check_setup.py](check_setup.py) | Synthetic arrays generated in memory |
| Compare four single-view encoders, clustering, natural cluster counts and bilingual prompts | [Foundation notebook](foundation_model_benchmark.ipynb) | Run steps 1–3, including the foundation benchmark |
| Study six views, patch descriptors, hierarchical alignment, classification and retrieval | [Detail notebook](detail_feature_extraction_benchmark.ipynb) | Run steps 1–4 |
| Check the original CLIP partitions | [Historical rerun](clip_kmeans_experiment_rerun.ipynb) | Four private workbooks described [below](#historical-clip-rerun) |

## 1. Install and check the environment

Use 64-bit Python 3.12. Run commands from the repository root. The first model run needs network access to download pretrained weights from Hugging Face and Torchvision unless they are already cached. Keep your virtual environment and model downloads outside the repository and any synchronized folder.

```sh
git clone https://github.com/MINDFUL-Lab/VietBuddha-Theravada-VisualSemantic.git
cd VietBuddha-Theravada-VisualSemantic
```

### Windows PowerShell

```powershell
.\setup_experiment_env.ps1
.\setup_vision_env.ps1 -Wheel cpu
& "$env:USERPROFILE\.venvs\vietbuddha\Scripts\Activate.ps1"
python check_setup.py
```

The first script uses the Windows Python launcher. If needed, pass `-PythonExe` with the path to a Python 3.12 executable. For a compatible NVIDIA GPU use `-Wheel cu118` in place of `-Wheel cpu` during setup. The experiment originally used PyTorch 2.7.1 and Torchvision 0.22.1 with CUDA 11.8 for detail extraction.

### Linux or macOS

```sh
python3.12 -m venv "$HOME/.venvs/vietbuddha"
. "$HOME/.venvs/vietbuddha/bin/activate"
python -m pip install -r requirements-experiment.txt
python -m pip install torch==2.7.1 torchvision==0.22.1
python -m pip install -r requirements-vision.txt
python -m pip check
python check_setup.py
```

On Linux the PyTorch command can use `--index-url https://download.pytorch.org/whl/cpu` or `--index-url https://download.pytorch.org/whl/cu118` to select a specific build. The offline checks exercise the label mappings, prompt inventory, view aggregation, clustering and parent alignment. They do not require model weights.

## 2. Prepare authorized inputs

The current extractors read only the first sheet of an Excel workbook. Each row needs a unique relative `filepath` and an integer `label`. The two fields suffice even if the original workbook also contains embeddings. Preserve row order across all runs.

This example uses invented names.

```text
VietBuddha-Theravada-VisualSemantic/
    private/
        manifest.xlsx
        images/
            site_A/
                example.jpg
```

A manifest entry `site_A/entrance/example.jpg` with label `1` resolves to `private/images/site_A/example.jpg`. The first path component identifies the temple for grouped evaluation. The category folder is omitted on disk. Each filename must be unique within its temple. Both slash styles are accepted.

[ontology.py](ontology.py) defines the ten leaf IDs and two four-group mappings. Leave the gap at ID 8 intact.

| Proposed semantic parent | Expert leaf IDs |
| --- | --- |
| Spatial organization | 1 entrances, 11 layout |
| Sacred buildings and halls | 2 vihara, 5 other halls |
| Monuments and ritual structures | 3 stupas, 4 shrines, 6 funerary monuments |
| Representational and symbolic | 7 statues, 9 murals and pictures, 10 other symbolic items |

The full pipeline assumes all ten classes, at least three examples per class for stratified three-fold evaluation, multiple temples with enough training examples in every split, and at least 150 common images for the largest PCA setting. The data and hardware used for a run affect the results. Store local copies of the manifests, model metadata and package versions with the generated outputs.

## 3. Extract features and run the single-view baseline

```sh
python extract_multimodel_features.py --manifest private/manifest.xlsx --raw-root private/images --device cpu
python run_foundation_benchmark.py
python run_hierarchical_benchmark.py
```

The first command encodes images with CLIP ViT-B/32, SigLIP B/16, DINOv2 Base and ResNet-50 using their standard transforms. The benchmark compares k-means, cosine average-linkage clustering and diagonal Gaussian mixtures. It also sweeps k from 2 through 15, evaluates HDBSCAN, fits grouped probes and tests English and Vietnamese class descriptions. Leave zero-shot evaluation enabled for the foundation notebook.

The foundation benchmark uses the **historical** four-group mapping for its k=4 comparison. The separate hierarchy script evaluates the **proposed semantic parents** on the same single-view encoders. Check `target_definition` before comparing scores.

## 4. Run the detail and hierarchy experiments

```sh
python extract_detail_features.py --manifest private/manifest.xlsx --raw-root private/images --device auto --image-batch-size 4
python benchmark_detail_features.py
python benchmark_detail_classification.py
python benchmark_role_weight_fusion.py
python benchmark_hierarchy_consistency.py
python validate_hierarchy.py
python visualize_diagnostics.py
```

Detail extraction applies EXIF orientation, pads the complete frame, and takes a center square and four corner crops. It tests CLIP at 224 px, SigLIP and ResNet-50 at 224 and 384 px, and DINOv2 with and without registers at 518 px. DINOv2 descriptors combine class tokens and pooled patch features. The patch mean excludes register tokens.

- The detail grid compares descriptors, aggregations, preprocessing and clustering on the common cache intersection. The role-weight sweep varies the contribution of the full frame, center and corners. The companion classification diagnostic uses fixed weights.
- The classification search reports stratified three-fold scores and leave-one-temple-out scores separately. The diagnostic figures use a fixed DINOv2 class-plus-patch view mean and a balanced linear SVM, so their predictions can be compared across splits.
- Flat parent recovery evaluates a four-cluster cut. Coarsening first aligns ten cluster IDs to leaf labels with the Hungarian algorithm, then maps those assignments to parents. Aligned accuracy describes agreement on this sample. Only the held-out classification protocols measure predictive transfer.
- The hierarchy scripts use 5,000 temple bootstrap draws. Each paired contrast reuses the same sampled temples across models. The validation script compares fixed single-view SigLIP and DINOv2 baselines with the selected parent solutions. Selecting configurations by adjusted Rand index (ARI) on the same images makes these comparisons exploratory.

### Resume and troubleshoot

Keep the default cache and output directories. Both extractors save batches and skip cached paths on a rerun. Use a fresh checkout or separate caches if you change the image content, labels, manifest order, model versions or precision. Reusing a path can otherwise reuse an old vector.

Inspect `manifest.csv`, `missing_images.csv` and any failure logs in each cache. Compare the common `evaluation_manifest.csv` with the input before interpreting results. Retain access to the raw images for montages and visual inspection. The full archive and the subset with available pixels can cover different temples.

For an extraction-only smoke test, add `--limit 1 --models dinov2_base_detail518 --output-root private/smoke` to the detail extraction command. Run the full commands with the default model lists before downstream analysis. Lower `--image-batch-size` to 1 for limited GPU memory. CPU works with `--device cpu`. Automatic CUDA extraction uses mixed precision, which can change numerical results. Use `--amp off` for full precision. The weight identifiers are in each extractor's `MODEL_SPECS`. For exact replication also record the downloaded revisions.

## 5. Open the notebooks

Start `python -m jupyter lab` from the active environment in the repository root. Select that environment's Python kernel. For a noninteractive run, write executed versions to a separate ignored directory.

```sh
python -m jupyter nbconvert --execute --to notebook --output-dir=outputs/executed --ExecutePreprocessor.timeout=1200 foundation_model_benchmark.ipynb
python -m jupyter nbconvert --execute --to notebook --output-dir=outputs/executed --ExecutePreprocessor.timeout=1200 detail_feature_extraction_benchmark.ipynb
```

The foundation notebook builds the cluster visualizations. To generate them without Jupyter use `python visualize_best_clusters.py`. CLIP and SigLIP average normalized text vectors per class. The DINOv2 example uses an image as its query and ranks other images by cosine similarity.

| Local directory | What to inspect |
| --- | --- |
| `encoded_features/`, `encoded_features_detail/` | Image manifests, model metadata, batch shards and consolidated arrays |
| `outputs/foundation-benchmark/` | Clustering grids, natural-k sweep, density results, prompts, grouped probes and semantic-parent baseline |
| `outputs/detail-feature-benchmark/` | Common image set, feature candidates, best assignments and montages |
| `outputs/detail-classification/` | Classifier summary, fold scores, fixed-probe predictions and confusion counts |
| `outputs/role-weight-fusion/` | Search grid, selected weights and classifier comparison |
| `outputs/hierarchy-consistency/`, `outputs/hierarchy-validation/` | Per-image alignment, paired contrasts, uncertainty intervals and parent composition |
| `outputs/diagnostics/` | Locally generated hierarchy, role-weight and classification figures |

## Historical CLIP rerun

[clip_kmeans_experiment_rerun.ipynb](clip_kmeans_experiment_rerun.ipynb) uses the base experiment dependencies and four original Excel exports in the repository root. It requires 577 rows from 20 temples in matching filepath order.

| Workbook | Required columns |
| --- | --- |
| `clip_embeddings_export.xlsx` | `filepath`, `label` and 512 `dim_*` columns in original order |
| `clip_umap_points.xlsx` | `filepath`, `x`, `y` |
| `kMean_4Cluster_clip_embeddings_export.xlsx`, `kMean_10Cluster_clip_embeddings_export.xlsx` | `filepath`, `cluster` |

```sh
python -m jupyter nbconvert --execute --to notebook --output-dir=outputs/executed --ExecutePreprocessor.timeout=1200 clip_kmeans_experiment_rerun.ipynb
```

The notebook checks the archived partitions up to a permutation of cluster IDs and writes comparisons under `outputs/clip-kmeans-rerun/`. [data-EDA-20.ipynb](data-EDA-20.ipynb) preserves the original interactive exploration for reference. It requires a separate FiftyOne installation, a class-directory image tree via `VIETBUDDHA_IMAGE_DIR`, and a dedicated local database. It is outside the reproduction sequence.

## Keeping inputs private

Executed notebooks can include photographs, file paths, labels and predictions. The ignore rules cover local inputs and generated directories, but Git still tracks changes to the four source notebooks. Use the output directory above. If a source notebook was executed in place, re-create its clean version from its corresponding builder after saving any edits to that builder. Review the staged diff before sharing.

```sh
python build_repro_notebook.py
python build_foundation_benchmark_notebook.py
python build_detail_feature_notebook.py
```
