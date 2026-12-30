"""Dataset loading and the stratified 80/10/10 split."""
from pathlib import Path

import cv2
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms as T

from .config import IMAGENET_MEAN, IMAGENET_STD, SEED


def read_label_csv(csv_path) -> pd.DataFrame:
    """Accepts APTOS 2019 (id_code, diagnosis) or EyePACS (image, level) label files."""
    df = pd.read_csv(csv_path)
    df = df.rename(columns={"image": "id_code", "level": "diagnosis"})
    if not {"id_code", "diagnosis"} <= set(df.columns):
        raise ValueError(f"{csv_path}: expected columns id_code,diagnosis (APTOS) or image,level (EyePACS)")
    return df[["id_code", "diagnosis"]].astype({"diagnosis": int})


def add_splits(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Stratified 80% train / 10% val / 10% test, so every split keeps the class ratio."""
    train, rest = train_test_split(df, test_size=0.2, stratify=df["diagnosis"], random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["diagnosis"], random_state=seed)
    out = df.copy()
    out["split"] = "train"
    out.loc[val.index, "split"] = "val"
    out.loc[test.index, "split"] = "test"
    return out


normalize = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

train_augment = T.Compose([
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomRotation(20),
    T.ColorJitter(brightness=0.2, contrast=0.2),
])


class FundusDataset(Dataset):
    """Reads images already preprocessed by prepare_data.py."""

    def __init__(self, df: pd.DataFrame, img_dir, train: bool = False):
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.train = train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = cv2.imread(str(self.img_dir / f"{row.id_code}.png"))
        if img is None:
            raise FileNotFoundError(self.img_dir / f"{row.id_code}.png")
        img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if self.train:
            img = train_augment(img)
        return normalize(img), torch.tensor(int(row.diagnosis))


def class_weights(labels, num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights for the loss, to counter class imbalance."""
    counts = torch.bincount(torch.as_tensor(list(labels)), minlength=num_classes).float().clamp(min=1)
    w = counts.sum() / (num_classes * counts)
    return w / w.mean()
