# AdaptITCD
# Individual Tree Crown Analysis

A modular deep learning framework for **Individual Tree Crown (ITC) detection, delineation, segmentation, and classification** using aerial imagery.

The project aims to provide a unified interface for integrating, fine-tuning, evaluating, and deploying deep learning models for individual tree analysis, with a particular focus on leveraging pretrained vision models and remote sensing foundation models.

## Key Features

- **Model Integration:** Support for architectures and pretrained backbones from PyTorch, Hugging Face, and Detectron2.
- **Flexible Fine-tuning:** Configurable training strategies, including full fine-tuning, frozen backbones, and parameter-efficient adaptation.
- **Multiple Tasks:** Support for object detection, instance segmentation, semantic segmentation, and tree species classification.
- **Geospatial Data:** Workflows for processing aerial imagery and geospatial datasets.
- **Evaluation & Analysis:** Tools for model evaluation, prediction analysis, and performance comparison.

## Project Structure

```text
├── configs/       # Experiment and runtime configurations
├── resources/     # Dataset statistics and model metadata
├── src/           # Core framework implementation
├── scripts/       # Training, inference, and evaluation scripts
├── notebooks/     # Research and exploratory notebooks
└── outputs/       # Experiment outputs and predictions
```

## Getting Started

Clone the repository:

```bash
git clone https://github.com/jazibzafar/AdaptITCD.git
cd AdaptITCD
```

Install the dependencies:

```bash
pip install -e .
```

Configure your experiment using a YAML configuration file in `configs/`, then run the corresponding script:

```bash
python scripts/train.py
```

## Project Status

This project is under active development. Its architecture is designed to be extensible, allowing new models, pretrained backbones, datasets, and adaptation strategies to be integrated with minimal changes to the core framework.

