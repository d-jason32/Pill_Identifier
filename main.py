import os
import random
from typing import Tuple, List

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

# =========================
#  CONFIG
# =========================
# These defaults match the provided Pillbox dataset in this repo.
DATA_DIR = "."
IMAGES_DIR = os.path.join(DATA_DIR, "pillbox_production_images")
ANNOTATIONS_CSV = os.path.join(DATA_DIR, "pillbox_metadata.csv")

# Pillbox columns to use
IMAGE_COL = "splimage"  # filename without extension in the metadata
LABEL_COL = "setid"     # change to another column (e.g., 'medicine_name') if desired

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 1e-4
RANDOM_SEED = 42
IMG_SIZE = 224  # for ResNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# =========================
#  DATASET
# =========================

class PillDataset(Dataset):
    def __init__(self, df: pd.DataFrame, label_to_idx: dict, transform=None):
        self.df = df.reset_index(drop=True)
        self.label_to_idx = label_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(IMAGES_DIR, row["filename"])
        label_str = row["label"]

        # Load image
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label_idx = self.label_to_idx[label_str]
        return image, label_idx


def load_annotations(csv_path: str, image_col: str, label_col: str) -> Tuple[pd.DataFrame, List[str]]:
    """
    Reads Pillbox metadata and returns a dataframe with filename/label columns.
    image_col should be the column that holds the base image name (no extension).
    label_col controls what the model predicts (e.g., setid or medicine_name).
    """
    df = pd.read_csv(csv_path)

    required = {image_col, label_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")

    # Keep rows that have both an image name and a label
    df = df[df[image_col].notna() & df[label_col].notna()].copy()

    # Build filename with .jpg extension if needed
    df["filename"] = df[image_col].astype(str).str.strip()
    df["filename"] = df["filename"].apply(
        lambda f: f if f.lower().endswith(".jpg") else f"{f}.jpg"
    )

    # Filter out any filenames that don't actually exist on disk
    df["filepath"] = df["filename"].apply(lambda f: os.path.join(IMAGES_DIR, f))
    df = df[df["filepath"].apply(os.path.exists)].copy()
    df = df.drop(columns=["filepath"])

    # Standardize label column name
    df = df.rename(columns={label_col: "label"})

    labels = sorted(df["label"].unique().tolist())
    return df[["filename", "label"]], labels


# =========================
#  MODEL
# =========================

def create_model(num_classes: int) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)
    return model


# =========================
#  TRAINING UTILITIES
# =========================

def train_one_epoch(model, dataloader, criterion, optimizer, epoch):
    model.train()
    running_loss = 0.0
    running_correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        running_correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = running_correct / total
    print(f"Epoch {epoch}: Train Loss={epoch_loss:.4f}, Train Acc={epoch_acc:.4f}")


def evaluate(model, dataloader, criterion, tag="Val"):
    model.eval()
    running_loss = 0.0
    running_correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            running_correct += (preds == labels).sum().item()
            total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = running_correct / total
    print(f"{tag}: Loss={epoch_loss:.4f}, Acc={epoch_acc:.4f}")
    return epoch_loss, epoch_acc


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =========================
#  MAIN
# =========================

def main():
    set_seed(RANDOM_SEED)

    # Load annotations
    df, labels = load_annotations(ANNOTATIONS_CSV, IMAGE_COL, LABEL_COL)
    print(f"Total images after filtering: {len(df)}")
    print(f"Number of classes: {len(labels)}")

    # Optionally: restrict to top N frequent labels (e.g. 30) to simplify
    # Uncomment if needed:
    # topN = 30
    # top_labels = df["label"].value_counts().nlargest(topN).index
    # df = df[df["label"].isin(top_labels)]
    # labels = sorted(df["label"].unique().tolist())
    # print(f"After limiting to top {topN} labels: {len(df)} images, {len(labels)} classes")

    label_to_idx = {label: i for i, label in enumerate(labels)}
    idx_to_label = {i: label for label, i in label_to_idx.items()}

    # Save label mapping
    pd.DataFrame(
        [{"idx": i, "label": lbl} for i, lbl in idx_to_label.items()]
    ).to_csv(os.path.join(OUTPUT_DIR, "label_map.csv"), index=False)

    # Train/val split
    train_df, val_df = train_test_split(
        df,
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=df["label"],
    )

    # Transforms
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    train_dataset = PillDataset(train_df, label_to_idx, transform=train_transform)
    val_dataset = PillDataset(val_df, label_to_idx, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # Model
    model = create_model(num_classes=len(labels)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0.0

    for epoch in range(1, NUM_EPOCHS + 1):
        train_one_epoch(model, train_loader, criterion, optimizer, epoch)
        _, val_acc = evaluate(model, val_loader, criterion, tag="Val")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_model.pt"))
            print(f"Saved new best model (Val Acc={best_val_acc:.4f})")

    print("Training finished. Best Val Acc:", best_val_acc)


if __name__ == "__main__":
    main()
