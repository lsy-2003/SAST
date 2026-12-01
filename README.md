# Stability-Aware Self-Training for CLIP under Cross-Modal Anchoring Mismatch

**NeurIPS 2026** · [Paper (OpenReview)](https://openreview.net/pdf?id=sKdtoMZXRC)

Siyuan Liu, Xinyang Chen, Xiucheng Li, Weili Guan, Liqiang Nie

This repository contains the implementation of **Stability-Aware Self-Training (SAST)** for adapting CLIP with limited target-domain supervision. SAST uses prediction histories to identify target samples with stable pseudo-labels. **Stability-Weighted Image Prototypes (SWIP)** use those samples to build class-wise visual anchors. A text-side refinement and an adaptive fusion rule combine the visual and textual predictions.

## Method overview

![SAST framework showing stability-weighted image prototypes, text prompt refinement, and adaptive fusion](assets/sast-framework.png)

[View the original figure (PDF)](assets/sast-framework.pdf)

## Installation

Training uses a CUDA-capable NVIDIA GPU. The paper reports experiments on a single NVIDIA A100 using CLIP ViT-B/32.

```bash
git clone https://github.com/lsy-2003/SAST.git
cd SAST
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pandas PyYAML ftfy regex
```

Use matching CUDA-enabled builds of PyTorch, TorchVision, and TorchAudio for your machine. The bundled CLIP loader downloads ViT-B/32 weights on first use and caches them under `~/.cache/clip`.

## Data preparation

Download the [benchmark archive from Kaggle](https://www.kaggle.com/datasets/konszer/cpl-datasets). If you have an authenticated Kaggle CLI, run the following from the SAST repository root to download and extract the archive into `data/`.

```bash
mkdir -p data
kaggle datasets download -d konszer/cpl-datasets -p data --unzip
```

If you download through the browser, extract the ZIP into `data/`. Move the dataset folders up one level if the ZIP adds a wrapper directory. Keep each dataset's images and metadata together.

| Benchmark | Config prefix | Directory under `data/` | Expected contents |
| --- | --- | --- | --- |
| Flowers102 | `flowers` | `Flowers102/` | `train/`, `val/`, `test/`, the corresponding `.txt` split lists, and `class_names.txt` |
| RESISC45 | `resisc` | `RESISC45/` | Image folders and `train.json`, `val.json`, `test.json` |
| DTD | `dtd` | `DTD/` | `train/`, `val/`, `test/`, the corresponding `.txt` split lists, and `class_names.txt` |
| EuroSAT | `eurosat` | `EuroSAT/` | `2750/`, `class_names.txt`, and `test.txt` |
| CUB-200-2011 | `cub` | `CUB/CUB_200_2011/` | `images/`, `images.txt`, `image_class_labels.txt`, `train_test_split.txt`, and `classes.txt` |
| FGVC-Aircraft | `fgvc` | `FGVCAircraft/` | `train/`, `val/`, `test/`, the corresponding `.txt` split lists, and `labels.txt` |

If the extracted archive spells the RESISC45 directory `RESICS45`, rename it to `RESISC45`. With this layout, set `data_dir: ./data` in the YAML. The [Flowers102 training example](#training-and-evaluation) uses this layout directly.

## Training and evaluation

The [configuration directory](config/classic_cv/SAST) contains one YAML file per benchmark and adaptation setting.

| Setting | Config pattern | Example |
| --- | --- | --- |
| Unsupervised learning (UL) | `<dataset>_ul.yaml` | `flowers_ul.yaml` |
| Semi-supervised learning (SSL) | `<dataset>.yaml` | `flowers.yaml` |
| Transductive zero-shot learning (TRZSL) | `<dataset>_tl.yaml` | `flowers_tl.yaml` |

For a Flowers102 SSL run, copy the configuration, then set the following keys in the copy. The dataset example uses `./data/Flowers102/`.

```bash
cp config/classic_cv/SAST/flowers.yaml config/classic_cv/SAST/flowers_local.yaml
```

```yaml
data_dir: ./data
v11_attr_path: semilearn/datasets/cv_datasets/attr/flowers.json
resume: false
overwrite: false
save_name: flowers_ssl_seed1
model_dir: ./training_dynamics/flowers_ssl_seed1/
```

Run the training command from the repository root.

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --c config/classic_cv/SAST/flowers_local.yaml --gpu 0 --seed 1
```

For other runs, use the matching YAML and attribute JSON file. Use a distinct `save_name` and `model_dir` for each seed. The shipped YAML files may contain machine-specific paths and enable overwriting. YAML values take precedence over matching command-line options.

The training script runs evaluation and writes logs and checkpoints under `<save_dir>/<save_name>/`. The paper reports averages over three seeds. UL and SSL use top-1 accuracy. TRZSL reports seen and unseen top-1 accuracy and their harmonic mean. The seen/unseen class splits are in [`split.json`](semilearn/datasets/cv_datasets/split.json).

## Repository structure

| Path | Contents |
| --- | --- |
| [`train.py`](train.py) | Training and evaluation entry point |
| [`config/classic_cv/SAST/`](config/classic_cv/SAST) | Experiment configurations |
| [`semilearn/algorithms/SAST/`](semilearn/algorithms/SAST) | SAST variants, text refinement, and training diagnostics |
| [`semilearn/datasets/cv_datasets/`](semilearn/datasets/cv_datasets) | Dataset loaders, attribute descriptions, and class splits |
| [`semilearn/nets/clip/`](semilearn/nets/clip) | CLIP backbone and prompt-learning modules |

## Citation

```bibtex
@misc{liu2026sast,
  title         = {Stability-Aware Self-Training for {CLIP} under Cross-Modal Anchoring Mismatch},
  author        = {Liu, Siyuan and Chen, Xinyang and Li, Xiucheng and Guan, Weili and Nie, Liqiang},
  year          = {2026},
  eprint        = {2611.40942},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.40942}
}
```
