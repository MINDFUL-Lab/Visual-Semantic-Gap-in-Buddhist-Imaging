# VietBuddha

**Do visually similar temple photographs share an architectural function?** VietBuddha compares clusters from frozen vision encoders with expert labels for Theravāda temples in Ho Chi Minh City. It also checks which errors stay within an architectural family and how well classifiers transfer to unseen temples.

[Reproduce the experiments](docs/reproduction.md) · [Explore the notebooks](notebooks/) · [Inspect the ontology](vietbuddha/ontology.py) · [View model settings](vietbuddha/features/models.py)

The public repository contains code and clean notebooks. The photographs, workbooks, embeddings, results and manuscript remain private. You can run the offline tests and preview the pipeline without the collection.

## Quick start

Clone the repository, then use Python 3.12 from the repository root. On Windows, open PowerShell and run the following commands. See [installation on Linux or macOS](docs/reproduction.md#linux-or-macos) for other platforms.

```powershell
git clone https://github.com/MINDFUL-Lab/VietBuddha-Theravada-VisualSemantic.git
cd VietBuddha-Theravada-VisualSemantic
.\environment\setup.ps1
& "$env:USERPROFILE\.venvs\vietbuddha\Scripts\Activate.ps1"
python -m vietbuddha check
python -m vietbuddha run --dry-run
```

With [authorized inputs](docs/reproduction.md#private-workspace) in place, choose one command. The pipeline runs independently of Jupyter.

| Goal | Command |
| --- | --- |
| Run from the original images | `python -m vietbuddha run` |
| Reuse saved image features | `python -m vietbuddha run --cached` |
| Run the single-view study | `python -m vietbuddha run --through clusters` |
| Resume at the detail analysis | `python -m vietbuddha run --from-stage detail` |
| Rerun one stage with its existing inputs | `python -m vietbuddha run --only classification` |

## How the experiments fit together

| Research question | Workflow | Open after the run |
| --- | --- | --- |
| How do CLIP, SigLIP, DINOv2 and ResNet-50 group the same photographs? | Single-view features → clustering, natural cluster counts and text queries → label comparisons | [Foundation benchmark](notebooks/foundation_model_benchmark.ipynb) |
| Do the full frame, local crops and patch tokens capture different details? | Six views → descriptor and classifier comparisons → view weighting | [Detail benchmark](notebooks/detail_feature_extraction_benchmark.ipynb) |
| Are errors concentrated within a parent category? | Direct four-cluster recovery and coarsened ten-cluster assignments → paired temple bootstrap | [Hierarchy and diagnostics](notebooks/detail_feature_extraction_benchmark.ipynb) |
| Can the original CLIP partitions be recovered? | Separate analysis of four historical workbooks | [Historical CLIP rerun](notebooks/clip_kmeans_experiment_rerun.ipynb) |

Run `python -m jupyter lab` to open the notebooks. Edit the `.ipynb` files directly. The package owns the current experiments and the notebooks explain the results, show figures and support interactive queries. Keep executed copies in a private output folder.

## Repository layout

```text
vietbuddha/
    __main__.py      Command-line interface
    pipeline.py      Stage order, inputs and execution
    ontology.py      Expert labels and the two four-group mappings
    features/        Model settings, extraction, views and cache management
    benchmarks/      Clustering, classification, hierarchy and validation
    plots/           Cluster examples, confusion matrices and diagnostics
notebooks/           Three editable workflows and an archived FiftyOne exploration
environment/         Windows setup and pinned dependencies
tests/               Offline checks with synthetic data
docs/                Input formats, run order and interpretation
```

For an existing checkout, the cache and output directory names are unchanged. Set `VIETBUDDHA_WORKSPACE` to the folder containing your caches before running Python or Jupyter. The [reproduction guide](docs/reproduction.md) covers device selection, output locations and rerunning individual stages.
