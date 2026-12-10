import torch
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split


class CUBDataset(Dataset):

    def __init__(self, root_dir, samples, transform=None):
        self.root_dir = Path(root_dir)
        self.image_dir = self.root_dir / "images"
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        img_path, label = self.samples[index]

        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def build_loaders(
    data_dir="dataset/CUB_200_2011",
    img_size=512,
    batch_size=1,
    num_workers=0,
    val_fraction=0.10
):

    root = Path(data_dir)

    required_files = [
        "images.txt",
        "image_class_labels.txt",
        "train_test_split.txt",
        "classes.txt"
    ]

    for filename in required_files:
        if not (root / filename).exists():
            raise FileNotFoundError(
                f"Missing dataset file: {root / filename}"
            )

    image_paths = {}

    with open(root / "images.txt", encoding="utf-8") as f:
        for line in f:
            image_id, path = line.strip().split(maxsplit=1)
            image_paths[int(image_id)] = path

    labels = {}

    with open(root / "image_class_labels.txt", encoding="utf-8") as f:
        for line in f:
            image_id, label = map(int, line.split())
            labels[image_id] = label - 1

    splits = {}

    with open(root / "train_test_split.txt", encoding="utf-8") as f:
        for line in f:
            image_id, is_train = map(int, line.split())
            splits[image_id] = is_train

    classes = []

    with open(root / "classes.txt", encoding="utf-8") as f:
        for line in f:
            _, class_name = line.strip().split(maxsplit=1)
            classes.append(class_name)

    train_samples = []
    test_samples = []

    for image_id, relative_path in image_paths.items():

        sample = (
            root / "images" / relative_path,
            labels[image_id]
        )

        if splits[image_id] == 1:
            train_samples.append(sample)
        else:
            test_samples.append(sample)

    indices = list(range(len(train_samples)))

    train_labels = [sample[1] for sample in train_samples]

    train_indices, val_indices = train_test_split(
        indices,
        test_size=val_fraction,
        random_state=42,
        stratify=train_labels
    )

    train_split = [train_samples[i] for i in train_indices]
    val_split = [train_samples[i] for i in val_indices]

    # Improved training augmentation
    train_transform = transforms.Compose([

        transforms.RandomResizedCrop(
            img_size,
            scale=(0.8, 1.0),
            ratio=(0.9, 1.1)
        ),

        transforms.RandomHorizontalFlip(p=0.5),

        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.15,
            hue=0.02
        ),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),

        transforms.RandomErasing(
            p=0.20,
            scale=(0.02, 0.08),
            ratio=(0.5, 2.0),
            value=0
        )

    ])

    # Validation and test: no random augmentation
    eval_transform = transforms.Compose([

        transforms.Resize(img_size),

        transforms.CenterCrop(img_size),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    ])

    train_dataset = CUBDataset(
        root, train_split, train_transform
    )

    val_dataset = CUBDataset(
        root, val_split, eval_transform
    )

    test_dataset = CUBDataset(
        root, test_samples, eval_transform
    )

    loader_args = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": False
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        **loader_args
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_args
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **loader_args
    )

    print("\nCUB-200-2011 DATASET INFORMATION")
    print("--------------------------------")
    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))
    print("Testing images:", len(test_dataset))
    print("Classes:", len(classes))
    print("Image size:", img_size)
    print("--------------------------------\n")

    return train_loader, val_loader, test_loader, classes