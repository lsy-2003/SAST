"""Per-step MaPLe reuse, scan views and batched SWIP candidate selection."""
from copy import copy
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision import transforms as T

from semilearn.datasets.augmentation import RandAugment
from semilearn.datasets.cv_datasets.datasetbase import BasicDataset


def make_step_forward(model):
    """Create inside train_step. Never share the graph across optimizer updates."""
    from semilearn.nets.clip.clip_nets import CLIPMapleWrapper

    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        return model
    if isinstance(model, torch.nn.DataParallel) and len(model.device_ids) > 1:
        return model
    if not isinstance(getattr(model, 'module', model), CLIPMapleWrapper):
        return model

    text = None

    def forward(images):
        nonlocal text
        # The weak teacher may be the first call when no anchors are available.
        # Encode with gradients enabled even then, but detach its teacher input.
        if text is None and not torch.is_grad_enabled():
            with torch.enable_grad():
                text = getattr(model, 'module', model).get_text_features_training()
        cached = text if torch.is_grad_enabled() else text.detach()
        out = model(images, scan_text_features=cached)
        if text is None:
            text = out['text_feat']
        return out

    return forward


class _ScanTransform:
    """Draw the same random parameters as the skipped strong view, without pixels."""
    def __init__(self, weak, ops):
        self.weak = weak
        self.ops = ops

    def __call__(self, image):
        result = self.weak(image)
        for op in self.ops:
            if isinstance(op, T.RandomResizedCrop):
                op.get_params(image, op.scale, op.ratio)
            elif isinstance(op, T.RandomCrop):
                # FGVC applies a fixed resize to crop size, then reflect padding.
                if op.padding:
                    torch.randint(0, 2 * op.padding + 1, size=(1,))
                    torch.randint(0, 2 * op.padding + 1, size=(1,))
            elif isinstance(op, T.RandomHorizontalFlip):
                torch.rand(1)
            elif isinstance(op, RandAugment):
                # randaugment.py draws n op choices, n magnitudes and one cutout.
                random.choices(op.augment_list, k=op.n)
                for _ in range(op.n):
                    random.random()
                if random.random() > 0:
                    np.random.random(2)
        return result


def scan_view(dataset):
    """Copy only metadata. Preserve the active transform (weak or validation)."""
    if isinstance(dataset, torch.utils.data.Subset):
        view = copy(dataset)
        view.dataset = scan_view(dataset.dataset)
        return view
    if type(dataset) is not BasicDataset or not dataset.is_ulb:
        return dataset
    strong = dataset.strong_transform
    if not isinstance(strong, T.Compose) or dataset.transform is None:
        return dataset
    ops = strong.transforms
    kinds = tuple(type(op) for op in ops)
    tail = (T.RandomHorizontalFlip, RandAugment, T.ToTensor, T.Normalize)
    if kinds == (T.Resize, T.RandomCrop) + tail:
        if (ops[0].size != ops[1].size or not isinstance(ops[1].padding, int)
                or ops[1].pad_if_needed):
            return dataset
    elif kinds not in ((T.Resize,) + tail, (T.RandomResizedCrop,) + tail):
        return dataset  # Unknown RNG behavior: use the original loader.
    view = copy(dataset)
    view.transform = _ScanTransform(dataset.transform, ops)
    view.alg = 'pseudolabel'  # BasicDataset's existing weak-only return path.
    return view


class CandidateBatches:
    """Keep feature batches on device and rank the pooled candidates globally."""
    def __init__(self):
        self.batches = []

    def __bool__(self):
        return bool(self.batches)

    @property
    def feature_dim(self):
        return self.batches[0][0].size(1)

    @property
    def device(self):
        return self.batches[0][0].device

    def add(self, features, labels, switches, indices):
        self.batches.append((features.detach().float(), labels, switches, indices))

    def groups(self, classes, score_dtype=torch.float32):
        if not self.batches:
            return
        feats, labels, switches, indices = map(torch.cat, zip(*self.batches))
        self.batches.clear()
        labels = labels.cpu().numpy()
        indices = indices.cpu().numpy()
        classes = list(classes)
        # TL excludes seen predictions before computing average ranks for ties.
        rows = np.flatnonzero(np.isin(labels, classes))
        if not len(rows):
            return
        rates = switches.float().cpu().numpy()[rows]
        scores = 1.0 - pd.Series(rates).rank(pct=True).fillna(0.5).to_numpy()
        # Class, descending stability, then original scan order (stable ties).
        order = np.lexsort((-scores, labels[rows]))
        rows = rows[order]
        keys, counts = np.unique(labels[rows], return_counts=True)
        offsets = dict(zip(keys, zip(counts.cumsum() - counts, counts)))
        order_gpu = torch.as_tensor(rows, device=feats.device)
        scores = torch.as_tensor(scores[order], device=feats.device, dtype=score_dtype)
        for c in classes:
            if c in offsets:
                start, count = offsets[c]
                part = slice(start, start + count)
                yield c, feats.index_select(0, order_gpu[part]), scores[part], indices[rows[part]]


def greedy_indices(features, scores, quota, text, penalty, support=(), cold_start=True):
    """Sequential selection within a class. Keep the running sum and mask on device."""
    normalized = F.normalize(features, dim=1)
    count = len(support)
    total = torch.stack(support).sum(0) if count else features.new_zeros(features.size(1))
    used = torch.zeros(len(features), dtype=torch.bool, device=features.device)
    selected = []
    for _ in range(min(quota, len(features))):
        adjusted = scores
        if text is not None:
            if count:
                proto = F.normalize(total / count, dim=0)
                proposals = F.normalize((proto[None] * count + normalized) / (count + 1), dim=1)
                similarity = F.cosine_similarity(proto, text, dim=0)
                adjusted = scores - penalty * (similarity - torch.mv(proposals, text)).clamp_min(0)
            elif cold_start:
                adjusted = scores - penalty * (1.0 - torch.mv(normalized, text))
        chosen = adjusted.masked_fill(used, -torch.inf).argmax().view(1)
        selected.append(chosen)
        total += features.index_select(0, chosen).squeeze(0)
        used.index_fill_(0, chosen, True)
        count += 1
    return torch.cat(selected) if selected else used.new_empty(0, dtype=torch.long)
