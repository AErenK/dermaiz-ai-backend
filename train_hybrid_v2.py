import os
from glob import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
from tqdm import tqdm

HAM_DIR = "data/ham10000"
HAM_METADATA_PATH = os.path.join(HAM_DIR, "HAM10000_metadata.csv")
HAM_IMAGES_DIR = os.path.join(HAM_DIR, "images")

PAD_DIR = "data/zr7vgbcyr2-1"
PAD_METADATA_PATH = os.path.join(PAD_DIR, "metadata.csv")
PAD_IMAGES_DIR = os.path.join(PAD_DIR, "images")

MODEL_SAVE_PATH = "dermaiz_hybrid_v2_efficientnet_b2.pth"

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

PAD_TO_HAM = {
    "ACK": "akiec",
    "SCC": "akiec",
    "BCC": "bcc",
    "SEK": "bkl",
    "MEL": "mel",
    "NEV": "nv",
}

IMG_SIZE = 260
BATCH_SIZE = 24
EPOCHS = 16
LR = 3e-4
SEED = 42


def load_hybrid_dataframe() -> pd.DataFrame:
    ham_df = pd.read_csv(HAM_METADATA_PATH)
    ham_df = ham_df[ham_df["dx"].isin(CLASSES)].copy()
    ham_df["img_path"] = ham_df["image_id"].apply(lambda x: os.path.join(HAM_IMAGES_DIR, f"{x}.jpg"))
    ham_df["group_id"] = "ham_" + ham_df["lesion_id"].astype(str)
    ham_df["source"] = "ham10000"
    ham_records = ham_df[["img_path", "dx", "group_id", "source"]]

    pad_df = pd.read_csv(PAD_METADATA_PATH)
    pad_df["dx"] = pad_df["diagnostic"].map(PAD_TO_HAM)
    pad_df = pad_df[pad_df["dx"].isin(CLASSES)].copy()

    png_map = {
        os.path.basename(p): p
        for p in glob(os.path.join(PAD_IMAGES_DIR, "**", "*.png"), recursive=True)
    }
    pad_df["img_path"] = pad_df["img_id"].map(png_map)
    pad_df = pad_df[pad_df["img_path"].notna()].copy()
    pad_df["group_id"] = "pad_" + pad_df["lesion_id"].astype(str)
    pad_df["source"] = "pad_ufes_20"
    pad_records = pad_df[["img_path", "dx", "group_id", "source"]]

    combined = pd.concat([ham_records, pad_records], ignore_index=True)
    print(f"HAM10000: {len(ham_records)} | PAD-UFES-20: {len(pad_records)} | Toplam: {len(combined)}")
    return combined


class HybridSkinDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(row["img_path"]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = CLASS_TO_IDX[row["dx"]]
        return image, label


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def split_without_leakage(df: pd.DataFrame):
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_idx, temp_idx = next(gss1.split(df, df["dx"], groups=df["group_id"]))
    train_df = df.iloc[train_idx].copy()
    temp_df = df.iloc[temp_idx].copy()

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_idx, test_idx = next(gss2.split(temp_df, temp_df["dx"], groups=temp_df["group_id"]))
    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()
    return train_df, val_df, test_df


def build_weighted_sampler(train_df: pd.DataFrame) -> WeightedRandomSampler:
    # Akıllı telefon görüntülerini (PAD-UFES-20) 2.5x daha sık örnekleyerek domain dengesi kur
    source_weights = train_df["source"].map({"ham10000": 1.0, "pad_ufes_20": 2.5}).values
    class_counts = train_df["dx"].value_counts()
    class_inv_sqrt = train_df["dx"].map(lambda c: 1.0 / np.sqrt(class_counts[c])).values
    sample_weights = torch.tensor(source_weights * class_inv_sqrt, dtype=torch.double)
    return WeightedRandomSampler(weights=sample_weights, num_samples=len(train_df), replacement=True)


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)


def evaluate_with_tta(model, df: pd.DataFrame, eval_transform, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for _, row in tqdm(df.iterrows(), total=len(df), desc="TTA Test"):
            pil_img = Image.open(row["img_path"]).convert("RGB")
            variants = [
                pil_img,
                pil_img.transpose(Image.FLIP_LEFT_RIGHT),
                pil_img.transpose(Image.FLIP_TOP_BOTTOM),
                pil_img.rotate(90, expand=False),
            ]
            batch = torch.stack([eval_transform(v) for v in variants]).to(device)
            probs = torch.softmax(model(batch), dim=1).mean(dim=0)
            all_preds.append(int(torch.argmax(probs).item()))
            all_labels.append(CLASS_TO_IDX[row["dx"]])
    return np.array(all_labels), np.array(all_preds)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    df = load_hybrid_dataframe()
    train_df, val_df, test_df = split_without_leakage(df)
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    print(f"Test PAD-UFES-20 sayısı: {(test_df['source'] == 'pad_ufes_20').sum()}")

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.72, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.22, contrast=0.22, saturation=0.18, hue=0.04),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    sampler = build_weighted_sampler(train_df)
    train_loader = DataLoader(
        HybridSkinDataset(train_df, train_transform),
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=0,
    )
    val_loader = DataLoader(HybridSkinDataset(val_df, eval_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(HybridSkinDataset(test_df, eval_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    pad_test_df = test_df[test_df["source"] == "pad_ufes_20"].copy()
    pad_test_loader = DataLoader(HybridSkinDataset(pad_test_df, eval_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    device = get_device()
    print(f"Kullanılan cihaz: {device} | Omurga: EfficientNet-B2 ({IMG_SIZE}x{IMG_SIZE})")

    model = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    model = model.to(device)

    # Karekök ters frekans ağırlığı + label smoothing
    counts = train_df["dx"].value_counts()
    raw_weights = np.array([1.0 / np.sqrt(counts[c]) for c in CLASSES], dtype=np.float32)
    norm_weights = raw_weights / raw_weights.mean()
    weights_tensor = torch.tensor(norm_weights, dtype=torch.float32).to(device)

    criterion = nn.CrossEntropyLoss(weight=weights_tensor, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_macro_f1 = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        scheduler.step()

        val_labels, val_preds = evaluate(model, val_loader, device)
        val_acc = float((val_labels == val_preds).mean())
        val_macro_f1 = float(f1_score(val_labels, val_preds, average="macro", zero_division=0))
        print(f"Epoch {epoch} | Loss: {running_loss / len(train_loader):.4f} | Val Acc: {val_acc:.4f} | Val Macro F1: {val_macro_f1:.4f}")

        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"  -> En iyi v2 model kaydedildi ({MODEL_SAVE_PATH}, Macro F1: {best_val_macro_f1:.4f})")

    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
    test_labels, test_preds = evaluate(model, test_loader, device)
    print("\n=== HİBRİT V2 MODEL TEST SONUÇLARI (EfficientNet-B2, Tek Görünüm) ===")
    print(classification_report(test_labels, test_preds, target_names=CLASSES, digits=4, zero_division=0))
    print("=== KARIŞIKLIK MATRİSİ (GENEL) ===")
    print(confusion_matrix(test_labels, test_preds))

    pad_labels, pad_preds = evaluate(model, pad_test_loader, device)
    print("\n=== YALNIZCA AKILLI TELEFON TESTİ (PAD-UFES-20 ALT KÜMESİ) ===")
    present_indices = sorted(list(set(pad_labels) | set(pad_preds)))
    present_names = [CLASSES[i] for i in present_indices]
    print(classification_report(pad_labels, pad_preds, labels=present_indices, target_names=present_names, digits=4, zero_division=0))

    tta_labels, tta_preds = evaluate_with_tta(model, pad_test_df, eval_transform, device)
    print("\n=== AKILLI TELEFON TESTİ + 4-YÖNLÜ TTA (PAD-UFES-20) ===")
    print(classification_report(tta_labels, tta_preds, labels=present_indices, target_names=present_names, digits=4, zero_division=0))


if __name__ == "__main__":
    main()
