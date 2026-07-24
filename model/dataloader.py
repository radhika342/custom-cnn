import os
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT_DIR = os.path.join(BASE_DIR, "dataset", "split")

IMG_SIZE = 96
BATCH_SIZE = 64
NUM_WORKERS = 0

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3,
                           saturation=0.2, hue=0.05),
    transforms.RandomGrayscale(p=0.1),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
    transforms.RandomErasing(p=0.2, scale=(0.02, 0.15)),
])

eval_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def get_datasets(data_dir=None, train_subdir="train"):

    root = data_dir if data_dir is not None else SPLIT_DIR

    train_ds = datasets.ImageFolder(root=os.path.join(
        root, train_subdir), transform=train_transforms)
    val_ds = datasets.ImageFolder(root=os.path.join(
        root, "val"), transform=eval_transforms)
    test_ds = datasets.ImageFolder(root=os.path.join(
        root, "test"), transform=eval_transforms)
    return train_ds, val_ds, test_ds


def get_test_loader(data_dir, batch_size=BATCH_SIZE):

    test_ds = datasets.ImageFolder(root=os.path.join(
        data_dir, "test"), transform=eval_transforms)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=False)
    return test_loader, test_ds.classes


def get_train_test_loaders(data_dir, train_subdir="train", batch_size=BATCH_SIZE):

    train_ds = datasets.ImageFolder(root=os.path.join(
        data_dir, train_subdir), transform=train_transforms)
    test_ds = datasets.ImageFolder(root=os.path.join(
        data_dir, "test"), transform=eval_transforms)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=False)
    return train_loader, test_loader


def get_loaders(data_dir=None, train_subdir="train", batch_size=BATCH_SIZE):
    train_ds, val_ds, test_ds = get_datasets(
        data_dir=data_dir, train_subdir=train_subdir)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=False)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    import torch

    train_ds, val_ds, test_ds = get_datasets()

    print("Dataset info (default: dataset/split)")
    print(f"  Classes     : {train_ds.classes}")
    print(f"  Class → idx : {train_ds.class_to_idx}")
    print(f"  Train size  : {len(train_ds)}")
    print(f"  Val size    : {len(val_ds)}")
    print(f"  Test size   : {len(test_ds)}")

    train_loader, val_loader, test_loader = get_loaders()

    images, labels = next(iter(train_loader))
    print(f"\nBatch image tensor shape : {images.shape}")
    print(f"Batch label tensor shape : {labels.shape}")
    print(f"Label values in batch    : {labels.unique().tolist()}")

    print("\nClass distribution in one train batch")
    for idx, cls in enumerate(train_ds.classes):
        count = (labels == idx).sum().item()
        print(f"  {cls:<10}: {count} samples")
