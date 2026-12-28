import json
from pathlib import Path
from torchvision import transforms
from .datasetbase import BasicDataset
from semilearn.datasets.augmentation import RandAugment
from semilearn.datasets.utils import split_ssl_data
from torchvision.transforms.functional import InterpolationMode
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

CORRECTION_DICT = {
    "annual crop land": "AnnualCrop",
    "brushland or shrubland": "HerbaceousVegetation",
    "highway or road": "Highway",
    "industrial buildings or commercial buildings": "Industrial",
    "pasture land": "Pasture",
    "permanent crop land": "PermanentCrop",
    "residential buildings or homes or apartments": "Residential",
    "lake or sea": "SeaLake",
    "river": "River",
    "forest": "Forest",
}


def _load_splits(data_dir):
    root = Path(data_dir) / "EuroSAT"
    image_root = (root / "2750").resolve()
    classnames = [name.strip() for name in (root / "class_names.txt").read_text().splitlines()]

    test_paths, test_targets = [], []
    with (root / "test.txt").open() as manifest:
        for line in manifest:
            if not line.strip():
                continue
            path, target = line.split()
            test_paths.append(str((image_root / path.split("@", 1)[-1]).resolve()))
            test_targets.append(int(target))

    # Filter the training candidates before UL/SSL sampling or the TL class split.
    test_set = set(test_paths)
    train_paths, train_targets = [], []
    for target, name in enumerate(classnames):
        folder = image_root / CORRECTION_DICT[name]
        for path in sorted(folder.glob("*.jpg")):
            path = str(path.resolve())
            if path not in test_set:
                train_paths.append(path)
                train_targets.append(target)

    return train_paths, train_targets, test_paths, test_targets, classnames


def _transforms(args):
    crop_size = args.img_size

    interpolation = InterpolationMode.BICUBIC

    transform_weak = transforms.Compose([
        transforms.Resize((crop_size, crop_size), interpolation=interpolation),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD)
    ])

    transform_strong = transforms.Compose([
        transforms.Resize((crop_size, crop_size), interpolation=interpolation),
        transforms.RandomHorizontalFlip(p=0.5),
        RandAugment(3, 5),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD)
    ])

    transform_val = transforms.Compose([
        transforms.Resize((crop_size, crop_size), interpolation=interpolation),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_MEAN, CLIP_STD)
    ])
    return transform_weak, transform_strong, transform_val


def get_eurosat(args, alg, name, num_labels, num_classes, data_dir='./data', include_lb_to_ulb=True):
    train_paths, train_targets, test_paths, test_targets, classnames = _load_splits(data_dir)
    transform_weak, transform_strong, transform_val = _transforms(args)
    lb_data, lb_targets, ulb_data, ulb_targets = split_ssl_data(
        args,
        train_paths,
        train_targets,
        num_classes,
        lb_num_labels=num_labels,
        ulb_num_labels=args.ulb_num_labels,
        lb_imbalance_ratio=args.lb_imb_ratio,
        ulb_imbalance_ratio=args.ulb_imb_ratio,
        include_lb_to_ulb=include_lb_to_ulb
    )


    lb_dset = BasicDataset(alg=alg, data=lb_data, targets=lb_targets, num_classes=num_classes,
                           transform=transform_weak, is_ulb=False, strong_transform=transform_strong)

    ulb_dset = BasicDataset(alg=alg, data=ulb_data, targets=ulb_targets, num_classes=num_classes,
                            transform=transform_weak, is_ulb=True, strong_transform=transform_strong)

    eval_dset = BasicDataset(alg=alg, data=test_paths, targets=test_targets, num_classes=num_classes,
                             transform=transform_val, is_ulb=False)
    test_dset = BasicDataset(alg=alg, data=test_paths, targets=test_targets, num_classes=num_classes,
                             transform=transform_val, is_ulb=False)
    print(f"[EuroSAT] #Labeled: {len(lb_dset)}, #Unlabeled: {len(ulb_dset)}, #Test: {len(test_dset)}")
    return lb_dset, ulb_dset, eval_dset, test_dset, classnames


def get_eurosat_tl(args, alg, name, num_classes, data_dir='./data'):
    train_paths, train_targets, test_paths, test_targets, classnames = _load_splits(data_dir)
    transform_weak, transform_strong, transform_val = _transforms(args)
    classname_to_idx = {name: i for i, name in enumerate(classnames)}

    split_config = json.loads(Path(__file__).with_name("split.json").read_text())["eurosat"]
    seen_classes = split_config["seen"]
    unseen_classes = split_config["unseen"]
    seen_indices = {classname_to_idx[name] for name in seen_classes}
    unseen_indices = {classname_to_idx[name] for name in unseen_classes}

    lb_data, lb_targets = [], []
    ulb_data, ulb_targets = [], []

    for path, target in zip(train_paths, train_targets):
        if target in seen_indices:
            lb_data.append(path)
            lb_targets.append(target)
        elif target in unseen_indices:
            ulb_data.append(path)
            ulb_targets.append(target)

    lb_dset = BasicDataset(alg=alg, data=lb_data, targets=lb_targets, num_classes=num_classes,
                           transform=transform_weak, is_ulb=False, strong_transform=transform_strong)

    ulb_dset = BasicDataset(alg=alg, data=ulb_data, targets=ulb_targets, num_classes=num_classes,
                            transform=transform_weak, is_ulb=True, strong_transform=transform_strong)

    test_dset = BasicDataset(alg=alg, data=test_paths, targets=test_targets, num_classes=num_classes,
                             transform=transform_val, is_ulb=False)

    print(f"[EuroSAT TL] Seen: {len(seen_classes)}, Unseen: {len(unseen_classes)}")
    print(f"[EuroSAT TL] #Labeled (Seen): {len(lb_dset)}, #Unlabeled (Unseen): {len(ulb_dset)}, #Test: {len(test_dset)}")

    return lb_dset, ulb_dset, test_dset, classnames, list(seen_classes), list(unseen_classes)
