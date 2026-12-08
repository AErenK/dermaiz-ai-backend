import os
from glob import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
from tqdm import tqdm

HAM_DIR = "data/ham10000"
HAM_METADATA_PATH = os.path.join(HAM_DIR, "HAM10000_metadata.csv")
HAM_IMAGES_DIR = os.path.join(HAM_DIR, "images")

PAD_DIR = "data/zr7vgbcyr2-1"
PAD_METADATA_PATH = os.path.join(PAD_DIR, "metadata.csv")
PAD_IMAGES_DIR = os.path.join(PAD_DIR, "images")

SKIN22_DIR = "data/skin_22"
MODEL_SAVE_PATH = "dermaiz_hybrid_v3_13class_b2.pth"

CLASSES = [
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
    "acne",
    "eczema",
    "infectious",
    "psoriasis",
    "warts",
    "normal",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

PAD_TO_TARGET = {
    "ACK": "akiec",
    "SCC": "akiec",
    "BCC": "bcc",
    "SEK": "bkl",
    "MEL": "mel",
    "NEV": "nv",
}

SKIN22_TO_TARGET = {
    "Acne": "acne",
    "Rosacea": "acne",
    "Actinic_Keratosis": "akiec",
    "Sun_Sunlight_Damage": "akiec",
    "Seborrh_Keratoses": "bkl",
    "Benign_tumors": "df",
    "Moles": "nv",
    "Vascular_Tumors": "vasc",
    "Vasculitis": "vasc",
    "Eczema": "eczema",
    "DrugEruption": "eczema",
    "Bullous": "eczema",
    "Tinea": "infectious",
    "Candidiasis": "infectious",
    "Infestations_Bites": "infectious",
    "Psoriasis": "psoriasis",
    "Lichen": "psoriasis",
    "Lupus": "psoriasis",
    "Warts": "warts",
    "Unknown_Normal": "normal",
    "Vitiligo": "normal",
}

IMG_SIZE = 260
BATCH_SIZE = 24
EPOCHS = 16
LR = 3e-4
SEED = 42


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


def load_skin22_split(split_name: str) -> pd.DataFrame:
    rows = []
    split_dir = os.path.join(SKIN22_DIR, split_name)
    for folder, target_cls in SKIN22_TO_TARGET.items():
        folder_path = os.path.join(split_dir, folder)
        if not os.path.isdir(folder_path):
            continue
        for fname in os.listdir(folder_path):
            if fname.startswith("."):
                continue
            ext = os.path.splitext(fname)[1].lower()
            if ext in {".jpg", ".jpeg", ".png", ".webp"}:
                rows.append({
                    "img_path": os.path.join(folder_path, fname),
                    "dx": target_cls,
                    "group_id": f"s22_{split_name}_{folder}_{fname}",
                    "source": "skin_22",
                })
    return pd.DataFrame(rows)


def load_all_splits():
    # 1. HAM10000
    ham_df = pd.read_csv(HAM_METADATA_PATH)
    ham_df = ham_df[ham_df["dx"].isin(CLASSES)].copy()
    ham_df["img_path"] = ham_df["image_id"].apply(lambda x: os.path.join(HAM_IMAGES_DIR, f"{x}.jpg"))
    ham_df["group_id"] = "ham_" + ham_df["lesion_id"].astype(str)
    ham_df["source"] = "ham10000"
    ham_records = ham_df[["img_path", "dx", "group_id", "source"]]

    # 2. PAD-UFES-20
    pad_df = pd.read_csv(PAD_METADATA_PATH)
    pad_df["dx"] = pad_df["diagnostic"].map(PAD_TO_TARGET)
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

    lesion_df = pd.concat([ham_records, pad_records], ignore_index=True)
    lesion_train, lesion_val, lesion_test = split_without_leakage(lesion_df)

    # 3. Skin Disease 22 (resmi train/test ayrımını koru, train'in %15'ini val yap)
    s22_train_full = load_skin22_split("train")
    s22_test = load_skin22_split("test")

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    s22_tr_idx, s22_val_idx = next(sss.split(s22_train_full, s22_train_full["dx"]))
    s22_train = s22_train_full.iloc[s22_tr_idx].copy()
    s22_val = s22_train_full.iloc[s22_val_idx].copy()

    train_df = pd.concat([lesion_train, s22_train], ignore_index=True)
    val_df = pd.concat([lesion_val, s22_val], ignore_index=True)
    test_df = pd.concat([lesion_test, s22_test], ignore_index=True)

    print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    print("Eğitim sınıf dağılımı:")
    print(train_df["dx"].value_counts().to_dict())
    return train_df, val_df, test_df


class Skin13Dataset(Dataset):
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


def build_weighted_sampler(train_df: pd.DataFrame) -> WeightedRandomSampler:
    source_weights = train_df["source"].map({
        "ham10000": 1.0,
        "pad_ufes_20": 2.2,
        "skin_22": 1.15,
    }).values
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


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    train_df, val_df, test_df = load_all_splits()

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
    train_loader = DataLoader(Skin13Dataset(train_df, train_transform), batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
    val_loader = DataLoader(Skin13Dataset(val_df, eval_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(Skin13Dataset(test_df, eval_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    pad_test_df = test_df[test_df["source"] == "pad_ufes_20"].copy()
    pad_test_loader = DataLoader(Skin13Dataset(pad_test_df, eval_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    device = get_device()
    print(f"Kullanılan cihaz: {device} | Omurga: EfficientNet-B2 ({IMG_SIZE}x{IMG_SIZE}) | 13 Sınıf")

    model = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    model = model.to(device)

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
            print(f"  -> En iyi 13-sınıflı v3 model kaydedildi ({MODEL_SAVE_PATH}, Macro F1: {best_val_macro_f1:.4f})")

    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
    test_labels, test_preds = evaluate(model, test_loader, device)
    print("\n=== 13 SINIFLI V3 MODEL TEST SONUÇLARI (HAM10000 + PAD-UFES-20 + SKIN22) ===")
    print(classification_report(test_labels, test_preds, target_names=CLASSES, digits=4, zero_division=0))
    print("=== KARIŞIKLIK MATRİSİ (13 SINIF) ===")
    print(confusion_matrix(test_labels, test_preds))

    pad_labels, pad_preds = evaluate(model, pad_test_loader, device)
    print("\n=== AKILLI TELEFON ALT KÜMESİ TESTİ (PAD-UFES-20) ===")
    present_indices = sorted(list(set(pad_labels)))
    present_names = [CLASSES[i] for i in present_indices]
    print(classification_report(pad_labels, pad_preds, labels=present_indices, target_names=present_names, digits=4, zero_division=0))


if __name__ == "__main__":
    main()
