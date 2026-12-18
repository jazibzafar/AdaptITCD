# AdaptITCD

A modular deep learning framework for **Individual Tree Crown (ITC) detection, delineation, segmentation, and classification** using aerial imagery.

The project aims to provide a unified interface for integrating, fine-tuning, evaluating, and deploying deep learning models for individual tree analysis, with a particular focus on leveraging pretrained vision models and remote sensing foundation models.

## Key Features

Goals of the framework (see [Project Status](#project-status) for what exists today):

- **Model Integration:** Support for architectures and pretrained backbones from PyTorch, Hugging Face, and Detectron2.
- **Flexible Fine-tuning:** Configurable training strategies, including full fine-tuning, frozen backbones, and parameter-efficient adaptation.
- **Multiple Tasks:** Support for object detection, instance segmentation, semantic segmentation, and tree species classification.
- **Geospatial Data:** Workflows for processing aerial imagery and geospatial datasets.
- **Evaluation & Analysis:** Tools for model evaluation, prediction analysis, and performance comparison.

## Project Status

This project is under active development. Today it implements one experiment: instance segmentation of tree crowns on the [OAM-TCD](https://huggingface.co/datasets/restor/tcd) dataset with a torchvision **Mask R-CNN**, comparing

- **backbones** with their pretrained weights: ResNet-50 (DeepForest), Swin-V2-B (SatlasPretrain aerial), ConvNeXt-S (DINOv3 LVD-1689M);
- **adaptation methods:** full fine-tuning (layer-wise LR decay), frozen backbone, LoRA;
- **amounts of training data:** subsets of the four training folds.

The architecture is designed to be extensible: a new backbone is one registry entry, a new architecture one config class and builder, a new task one training engine.

## Project Structure

```text
├── adapt_itc/
│   ├── io/          # all config and run IO: config schema + defaults, run dirs, model export
│   ├── datasets/    # OAM-TCD COCO-style dataset and Lightning data module
│   ├── models/      # architectures (Mask R-CNN), backbones, pretrained-weight loading
│   ├── training/    # adaptation strategies (full / frozen / LoRA), optimizers, engines, metrics
│   └── inference/   # single-image prediction and offline post-processing
├── configs/
│   ├── paths/       # machine-specific paths (data, outputs, backbone weights)
│   ├── experiments/ # experiment configs
│   ├── sweeps/      # grids of experiments
│   └── debug/       # quick smoke-test configs
├── scripts/         # train.py, predict.py, collect.py
├── tests/           # pytest suite (CPU, synthetic data)
├── docs/            # design notes, fixes and known issues
└── resources/       # dataset statistics and model metadata
```

## Getting Started

Clone the repository and install it (Python ≥ 3.14) into a fresh environment:

```bash
git clone https://github.com/jazibzafar/AdaptITCD.git
cd AdaptITCD
pip install -e ".[dev]"     # extras: plot, vit, dev, all
```

### Configuration

Two YAML files describe a run:

- **Paths** (`--paths`): where this machine keeps the data, the outputs and the pretrained backbone
  weights. Copy `configs/paths/local.yaml` and edit it. Paths never appear in experiment configs,
  so experiment files are the same on every machine.
- **Experiment** (`--config`): only the required fields and what differs from the defaults. Every
  default lives in `adapt_itc/io/config.py`; unknown keys and wrong types are rejected when the
  file is loaded. A file can inherit from another with `base: <path>`, and a `grid:` turns it into
  a sweep.

```yaml
# configs/experiments/maskrcnn_oamtcd.yaml
experiment: {seed_tag: s1}
model:
  arch: maskrcnn
  backbone: {name: convnext_small, weights: dinov3_lvd1689m}
adaptation: {method: lora}
data: {train_folds: [0, 1, 2, 3]}
```

### Training

```bash
# one experiment (or a run's saved config.yaml, to repeat it)
python scripts/train.py --paths configs/paths/local.yaml --config configs/experiments/maskrcnn_oamtcd.yaml
# a quick check that everything runs (one batch)
python scripts/train.py --paths configs/paths/local.yaml --config configs/debug/smoke.yaml

# a sweep: list the combinations, then run one, several, or all of them
python scripts/train.py --paths configs/paths/local.yaml --config configs/sweeps/main_grid.yaml --list
python scripts/train.py --paths configs/paths/local.yaml --config configs/sweeps/main_grid.yaml --index 17
python scripts/train.py --paths configs/paths/local.yaml --config configs/sweeps/main_grid.yaml --index 3,17,40-45
python scripts/train.py --paths configs/paths/local.yaml --config configs/sweeps/main_grid.yaml --all
```

`--index` takes SLURM array indices directly (`--index $SLURM_ARRAY_TASK_ID`). With several
indices or `--all`, each run is a separate process; failed indices are printed at the end, ready
to pass to `--index` again.

Each run writes a new directory, `<output_root>/[<group>/]<name>/`, where the name encodes the
seed, backbone, weights, method and training folds (e.g. `s1_convnext_small.dinov3_lvd1689m_lora_f0123`):

| File | Contents |
|---|---|
| `config.yaml` | the full resolved config (no machine paths) |
| `metadata.yaml` | git commit, package versions, paths, weights file and its hash, GPU |
| `model.pt` | the tested weights and the config, for prediction |
| `results.yaml` | test metrics (COCO MAP for boxes and masks), which checkpoint was tested, training time and memory. Written last: a run without it did not finish |
| `tb/` | TensorBoard logs |

### Prediction and results

```bash
python scripts/predict.py --model <run_dir or model.pt> --image tile.tif [--out pred.png]
python scripts/collect.py --paths configs/paths/local.yaml [--group main_grid] -o results.csv
```

`collect.py` writes one CSV row per run: its settings, whether it finished, and all its results.

### Tests

```bash
pytest -m "not slow"    # runs on CPU with synthetic data; drop -m to include the full-size backbones
ruff check && ruff format --check
```

Known issues, fixed bugs and the runs they affect are tracked in
[`docs/fixes_and_known_issues.md`](docs/fixes_and_known_issues.md).
