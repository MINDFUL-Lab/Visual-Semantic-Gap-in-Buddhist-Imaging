# Reproducing VietBuddha

[Repository overview](../README.md) · [Private workspace](#private-workspace) · [Pipeline stages](#pipeline-stages) · [Notebooks](#notebooks) · [Historical CLIP rerun](#historical-clip-rerun)

The offline tests use synthetic inputs. Running the study requires authorized access to the image collection or its caches. The historical CLIP notebook has separate workbook requirements.

## Installation

Use 64-bit Python 3.12. Run every command from the checkout root. Keep the checkout, virtual environment and downloaded model weights outside synchronized folders. If you already cloned the repository, skip the clone command.

```sh
git clone https://github.com/MINDFUL-Lab/VietBuddha-Theravada-VisualSemantic.git
cd VietBuddha-Theravada-VisualSemantic
```

### Windows PowerShell

```powershell
.\environment\setup.ps1 -Wheel cpu
& "$env:USERPROFILE\.venvs\vietbuddha\Scripts\Activate.ps1"
```

The [setup script](../environment/setup.ps1) creates a virtual environment, installs the pinned packages and verifies imports. It uses the Windows Python launcher. Pass `-PythonExe` with a Python 3.12 executable path if needed. For compatible NVIDIA hardware use `-Wheel cu118`. The original detail extraction used PyTorch 2.7.1 and Torchvision 0.22.1 with CUDA 11.8.

### Linux or macOS

```sh
python3.12 -m venv "$HOME/.venvs/vietbuddha"
. "$HOME/.venvs/vietbuddha/bin/activate"
python -m pip install -r environment/requirements-experiment.txt
python -m pip install torch==2.7.1 torchvision==0.22.1
python -m pip install -r environment/requirements-vision.txt
python -m pip check
```

On Linux you can append `--index-url https://download.pytorch.org/whl/cpu` or `--index-url https://download.pytorch.org/whl/cu118` to the Torch installation command.

### Verify the checkout

```sh
python -m vietbuddha check
python -m vietbuddha run --dry-run
python -m vietbuddha run --help
```

The checks cover the ontology, prompt cache, six-view pooling, row alignment, held-out temples, notebook hygiene and pipeline controls. Previewing a run lists its commands without reading the dataset or downloading models.

## Private workspace

The workspace holds all private inputs, saved features and generated outputs. By default it is the checkout root. To keep it separate, set an absolute path in your terminal **before** launching Python or Jupyter. A folder that already contains the two feature caches can be used directly. Reruns replace generated files in the selected workspace. Use a separate workspace to preserve a previous run.

```powershell
$env:VIETBUDDHA_WORKSPACE = Join-Path $env:USERPROFILE "vietbuddha-private"
```

On Linux or macOS use `export VIETBUDDHA_WORKSPACE="$HOME/vietbuddha-private"`. Restart the notebook kernel if you change this setting.

```text
<workspace>/
    private/
        manifest.xlsx
        images/
            site_A/
                example.jpg
        historical/                 Optional original workbooks
    encoded_features/              Created by extract-baseline
    encoded_features_detail/       Created by extract-detail
    outputs/                       Created by the experiments
```

The current extractors read only the first sheet of an Excel workbook. Each row needs a unique relative `filepath` and an integer `label`. The two fields suffice even if the original workbook also contains embeddings. Preserve row order across all runs.

A manifest entry `site_A/entrance/example.jpg` with label `1` resolves to `private/images/site_A/example.jpg`. The first path component identifies the temple for grouped evaluation. The category folder is omitted on disk. Each filename must be unique within its temple. Both slash styles are accepted.

[ontology.py](../vietbuddha/ontology.py) defines the ten leaf IDs and two four-group mappings. Leave the gap at ID 8 intact.

| Proposed semantic parent | Expert leaf IDs |
| --- | --- |
| Spatial organization | 1 entrances, 11 layout |
| Sacred buildings and halls | 2 vihara, 5 other halls |
| Monuments and ritual structures | 3 stupas, 4 shrines, 6 funerary monuments |
| Representational and symbolic | 7 statues, 9 murals and pictures, 10 other symbolic items |

The full pipeline assumes all ten classes, at least three examples per class for stratified three-fold evaluation, multiple temples with enough training examples in every split, and at least 150 common images for the largest PCA setting. The data and hardware used for a run affect the results. Store local copies of the manifests, model metadata and package versions with the generated outputs.

## Pipeline stages

Start from the images with `python -m vietbuddha run`. If the manifest or images are elsewhere, use `python -m vietbuddha run --manifest "/path/to/manifest.xlsx" --raw-root "/path/to/images"`. A first extraction needs access to Hugging Face and Torchvision unless pretrained weights are already cached.

| Stage in execution order | What it produces |
| --- | --- |
| [extract-baseline](../vietbuddha/features/baseline.py) | Standard single-view features for CLIP ViT-B/32, SigLIP B/16, DINOv2 Base and ResNet-50 |
| [foundation](../vietbuddha/benchmarks/foundation.py) | Cluster grids, natural-k sweep, HDBSCAN, held-out probes and bilingual zero-shot results |
| [parents](../vietbuddha/benchmarks/parents.py) | Direct four-cluster comparison with the proposed semantic parents |
| [clusters](../vietbuddha/plots/clusters.py) | Expert and cluster projections, aligned confusion matrices and representative photographs |
| [extract-detail](../vietbuddha/features/detail.py) | Six views, patch descriptors and per-view caches |
| [detail](../vietbuddha/benchmarks/detail.py) | Matched candidates, winning partitions, class composition, montages and grouped probes |
| [classification](../vietbuddha/benchmarks/classification.py) | Classifier, representation and split comparisons |
| [roles](../vietbuddha/benchmarks/roles.py) | Search over weights for global, center and corner views |
| [hierarchy](../vietbuddha/benchmarks/hierarchy.py) | Direct and coarsened parent recovery, per-image errors and paired contrasts |
| [validation](../vietbuddha/benchmarks/validation.py) | Comparisons with fixed single-view baselines and uncertainty intervals |
| [diagnostics](../vietbuddha/plots/diagnostics.py) | Fixed-probe predictions, confusion matrices and class recalls |

### Rerun or resume

```sh
# Reuse both image caches and regenerate every analysis.
python -m vietbuddha run --cached

# Inspect the first part without extracting any new features.
python -m vietbuddha run --cached --through clusters

# Resume at the detail stage using completed image caches.
python -m vietbuddha run --from-stage detail

# Repeat one analysis after its prerequisites have run.
python -m vietbuddha run --only classification

# Rerun the final hierarchy checks against saved partitions.
python -m vietbuddha run --from-stage hierarchy --through diagnostics
```

Ranges include both endpoints. `--only` runs one stage using existing inputs. `--cached` skips both image extractors. The foundation stage also reuses matching text embeddings. Missing or outdated text embeddings require the CLIP and SigLIP weights. The runner checks each stage's inputs and stops on the first failure. Resume with the same workspace and extraction options.

The baseline defaults to CPU and detail extraction selects CUDA when available. Override both with `--device cpu` or `--device cuda`. Reduce `--image-batch-size` from 4 to 1 if GPU memory is limited. For advanced options, invoke a module directly.

```sh
python -m vietbuddha.features.detail --help
python -m vietbuddha.features.detail --limit 1 --models dinov2_base_detail518 --device cpu --output-root private/smoke
```

The explicit smoke-test output path is relative to the command's working directory. Keep this partial cache separate from study runs. For full-precision CUDA detail extraction, run `python -m vietbuddha.features.detail --amp off` and continue at `detail` once the single-view stages are complete.

### Cache compatibility and numerical reproducibility

- Each extractor saves batch shards and a consolidated NumPy file per model. Use the default model lists for the pipeline. Review `manifest.csv`, `missing_images.csv`, any `failed_images.csv` files and the final `evaluation_manifest.csv`. The original workbook and available pixels can cover different temples.
- Resume extraction only with the same manifest order, labels, original pixels, model revisions and precision. The shard lookup uses file paths. Choose a fresh workspace when these inputs change. Retain access to the image paths recorded in the manifests for montages and retrieval.
- The [checkpoint inventory](../vietbuddha/features/models.py) identifies models and input sizes. Record downloaded model revisions, package versions and device metadata alongside the outputs. CUDA automatic mixed precision and numerical-library threading can change scores.
- In local reproduction checks, 12 OpenBLAS threads recovered the archived PCA-based scores and logistic regression predictions that differed with one thread. To repeat that setting, use `$env:OPENBLAS_NUM_THREADS = "12"` in PowerShell or `export OPENBLAS_NUM_THREADS=12` in a POSIX shell before starting Python. Record your BLAS implementation and thread count. A fixed random seed alone cannot guarantee identical results on different machines.
- A held-out temple or resampled group of temples can omit a class that the model predicts. When scikit-learn warns about this, balanced accuracy averages recall over the classes present in that evaluation sample.

## Interpretation

The foundation stage compares k-means, cosine average-linkage clustering and diagonal Gaussian mixtures. It sweeps k from 2 through 15 and evaluates density-based clustering separately. The four-group target in `foundation` is historical. The `parents` and `detail` stages use the proposed semantic families. Check `target_definition` before comparing scores.

Detail extraction applies EXIF orientation, pads the complete frame, and takes a center square and four corner crops. It tests CLIP at 224 px, SigLIP and ResNet-50 at 224 and 384 px, and DINOv2 with and without registers at 518 px. DINOv2 descriptors combine class tokens and pooled patch features. The patch mean excludes register tokens.

- The detail grid compares descriptors, aggregations, preprocessing and clustering on the common cache intersection. The role-weight sweep varies the contribution of the full frame, center and corners. The companion classification diagnostic uses fixed weights.
- The classification search reports stratified three-fold scores and leave-one-temple-out scores separately. The diagnostic figures use a fixed DINOv2 class-plus-patch view mean and a balanced linear SVM, so their predictions can be compared across splits.
- Flat parent recovery evaluates a four-cluster cut. Coarsening first aligns ten cluster IDs to leaf labels with the Hungarian algorithm, then maps those assignments to parents. Aligned accuracy describes agreement on this sample. Only the held-out classification protocols measure predictive transfer.
- The hierarchy scripts use 5,000 temple bootstrap draws. Each paired contrast reuses the same sampled temples across models. The validation script compares fixed single-view SigLIP and DINOv2 baselines with the selected parent solutions. Selecting configurations by adjusted Rand index (ARI) on the same images makes these comparisons exploratory.

## Notebooks

Start `python -m jupyter lab` from the active environment. Use the same Python kernel and workspace as the CLI. Open the [foundation notebook](../notebooks/foundation_model_benchmark.ipynb) after `clusters` or the [detail notebook](../notebooks/detail_feature_extraction_benchmark.ipynb) after `diagnostics`. CLIP and SigLIP compare photographs with normalized text prototypes. The DINOv2 example ranks other photographs by cosine similarity to a query image.

The tracked notebooks are the editable sources. To save an executed copy in an ignored directory under the checkout, use the following commands. Replace `outputs/executed` with an absolute private directory to keep those copies outside the checkout.

```sh
python -m jupyter nbconvert --execute --to notebook --output-dir=outputs/executed --ExecutePreprocessor.timeout=1200 notebooks/foundation_model_benchmark.ipynb
python -m jupyter nbconvert --execute --to notebook --output-dir=outputs/executed --ExecutePreprocessor.timeout=1200 notebooks/detail_feature_extraction_benchmark.ipynb
```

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

[clip_kmeans_experiment_rerun.ipynb](../notebooks/clip_kmeans_experiment_rerun.ipynb) uses the base experiment dependencies and four original Excel exports in the workspace under `private/historical/`. Older workspaces with all four workbooks directly at the workspace root are supported when `private/historical/` is absent. It requires 577 rows from 20 temples in matching filepath order.

| Workbook | Required columns |
| --- | --- |
| `clip_embeddings_export.xlsx` | `filepath`, `label` and 512 `dim_*` columns in original order |
| `clip_umap_points.xlsx` | `filepath`, `x`, `y` |
| `kMean_4Cluster_clip_embeddings_export.xlsx`, `kMean_10Cluster_clip_embeddings_export.xlsx` | `filepath`, `cluster` |

```sh
python -m jupyter nbconvert --execute --to notebook --output-dir=outputs/executed --ExecutePreprocessor.timeout=1200 notebooks/clip_kmeans_experiment_rerun.ipynb
```

The notebook checks the archived partitions up to a permutation of cluster IDs and writes comparisons under `outputs/clip-kmeans-rerun/`. [data-EDA-20.ipynb](../notebooks/archive/data-EDA-20.ipynb) preserves the original interactive exploration for reference. It requires a separate FiftyOne installation, a class-directory image tree via `VIETBUDDHA_IMAGE_DIR`, and a dedicated local database. It is outside the reproduction sequence.

## Sharing changes

Clear all outputs before saving a source notebook for Git. An executed notebook can embed photographs, labels, predictions and local paths. The [ignore rules](../.gitignore) exclude inputs and generated files by default. Git still tracks edits to existing sources. Run `python -m vietbuddha check` and inspect `git diff --cached` before sharing. Never stage private research materials.
