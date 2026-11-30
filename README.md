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

Download the six benchmarks from the [CPL datasets collection on Kaggle](https://www.kaggle.com/datasets/konszer/cpl-datasets). The [CPL data preparation guide](https://github.com/vanillaer/CPL-ICML2024#data-preparation) documents the download and dataset layout. The [CAP data guide](https://github.com/Noahwangyuchen/CAP#data) describes the split and class metadata.

With the Kaggle CLI installed and authenticated, you can download the same archive from the command line.

```bash
kaggle datasets download -d konszer/cpl-datasets
```

Extract the archive and keep the image folders, class-name files, and split files together. Match the directory names below, which are read by the SAST loaders. Set `data_dir` to the **parent** of the dataset folders. For example, if Flowers102 is at `./data/Flowers102/`, set `data_dir: ./data`.

| Benchmark | Config prefix | Directory under `data_dir` |
| --- | --- | --- |
| Flowers102 | `flowers` | `Flowers102/` |
| RESISC45 | `resisc` | `RESISC45/` |
| DTD | `dtd` | `DTD/` |
| EuroSAT | `eurosat` | `EuroSAT/` |
| CUB-200-2011 | `cub` | `CUB/CUB_200_2011/` |
| FGVC-Aircraft | `fgvc` | `FGVCAircraft/` |

The [dataset loaders](semilearn/datasets/cv_datasets) specify the exact filenames for each benchmark. For example, Flowers102 uses `class_names.txt` and the `train.txt`, `val.txt`, and `test.txt` split lists. RESISC45 uses JSON split files.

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
@inproceedings{liu2026sast,
  title     = {Stability-Aware Self-Training for {CLIP} under Cross-Modal Anchoring Mismatch},
  author    = {Liu, Siyuan and Chen, Xinyang and Li, Xiucheng and Guan, Weili and Nie, Liqiang},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=sKdtoMZXRC}
}
```
