import copy
import math
import os
from glob import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
from tqdm import tqdm

# ==========================================================================
# Dermaİz Hibrit v4 — 13 Sınıf (ConvNeXt-Tiny, 288x288)
# v3'e göre iyileştirmeler:
#   1. Çift dengeleme kaldırıldı (sadece WeightedRandomSampler + Focal Loss)
#   2. Differential LR + 2 epoch Linear Warmup + CosineAnnealingLR
#   3. Mixup (p=0.35) + RandomErasing + Gradient Clipping (1.0)
#   4. EMA (Exponential Moving Average) ağırlık takibi
#   5. 4-yönlü Test-Time Augmentation (TTA) değerlendirmesi
#   6. Varsa v3 (EfficientNet-B2) ile otomatik Ensemble testi
# ==========================================================================

HAM_DIR = "data/ham10000"
HAM_METADATA_PATH = os.path.join(HAM_DIR, "HAM10000_metadata.csv")
HAM_IMAGES_DIR = os.path.join(HAM_DIR, "images")

PAD_DIR = "data/zr7vgbcyr2-1"
PAD_METADATA_PATH = os.path.join(PAD_DIR, "metadata.csv")
PAD_IMAGES_DIR = os.path.join(PAD_DIR, "images")

SKIN22_DIR = "data/skin_22"

V3_MODEL_PATH = "dermaiz_hybrid_v3_13class_b2.pth"
MODEL_SAVE_PATH = "dermaiz_hybrid_v4_13class_convnext_tiny.pth"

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

IMG_SIZE = 288
V3_IMG_SIZE = 260
BATCH_SIZE = 24
EPOCHS = 20
WARMUP_EPOCHS = 2
BACKBONE_LR = 1e-4
HEAD_LR = 5e-4
WEIGHT_DECAY = 1e-2
MIXUP_PROB = 0.35
MIXUP_ALPHA = 0.2
FOCAL_GAMMA = 1.5
LABEL_SMOOTHING = 0.05
EMA_DECAY = 0.995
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
    ham_df = pd.read_csv(HAM_METADATA_PATH)
    ham_df = ham_df[ham_df["dx"].isin(CLASSES)].copy()
    ham_df["img_path"] = ham_df["image_id"].apply(lambda x: os.path.join(HAM_IMAGES_DIR, f"{x}.jpg"))
    ham_df["group_id"] = "ham_" + ham_df["lesion_id"].astype(str)
    ham_df["source"] = "ham10000"
    ham_records = ham_df[["img_path", "dx", "group_id", "source"]]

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
        "pad_ufes_20": 2.0,
        "skin_22": 1.1,
    }).values
    class_counts = train_df["dx"].value_counts()
    # Yumuşak ters-karekök dengeleme (çift ağırlık olmadan tek merkezden)
    class_inv_sqrt = train_df["dx"].map(lambda c: 1.0 / (class_counts[c] ** 0.45)).values
    sample_weights = torch.tensor(source_weights * class_inv_sqrt, dtype=torch.double)
    return WeightedRandomSampler(weights=sample_weights, num_samples=len(train_df), replacement=True)


class FocalCrossEntropyLoss(nn.Module):
    def __init__(self, gamma: float = 1.5, label_smoothing: float = 0.05):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none", label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** self.gamma) * ce
        return focal.mean()


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


def build_convnext_tiny(num_classes: int) -> nn.Module:
    model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Linear(in_features, num_classes)
    return model


def build_efficientnet_b2(num_classes: int) -> nn.Module:
    model = models.efficientnet_b2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def lr_lambda(epoch: int) -> float:
    if epoch < WARMUP_EPOCHS:
        return float(epoch + 1) / float(max(1, WARMUP_EPOCHS))
    progress = float(epoch - WARMUP_EPOCHS) / float(max(1, EPOCHS - WARMUP_EPOCHS))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def predict_probs(model: nn.Module, loader: DataLoader, device: torch.device, use_tta: bool = False):
    model.eval()
    all_probs, all_labels = [], []
    for images, labels in loader:
        images = images.to(device)
        if use_tta:
            views = [
                images,
                torch.flip(images, dims=[3]),
                torch.flip(images, dims=[2]),
                torch.flip(images, dims=[2, 3]),
            ]
            probs = sum(F.softmax(model(v), dim=1) for v in views) / float(len(views))
        else:
            probs = F.softmax(model(images), dim=1)
        all_probs.append(probs.cpu().numpy())
        all_labels.extend(labels.numpy())
    return np.array(all_labels), np.concatenate(all_probs, axis=0)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    train_df, val_df, test_df = load_all_splits()

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.68, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(35),
        transforms.ColorJitter(brightness=0.22, contrast=0.22, saturation=0.18, hue=0.04),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.12)),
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

    device = get_device()
    print(f"Cihaz: {device} | Omurga: ConvNeXt-Tiny ({IMG_SIZE}x{IMG_SIZE}) | 13 Sınıf")

    model = build_convnext_tiny(len(CLASSES)).to(device)
    ema = ModelEMA(model, decay=EMA_DECAY)
    criterion = FocalCrossEntropyLoss(gamma=FOCAL_GAMMA, label_smoothing=LABEL_SMOOTHING)

    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("classifier")]
    head_params = [p for n, p in model.named_parameters() if n.startswith("classifier")]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": BACKBONE_LR},
            {"params": head_params, "lr": HEAD_LR},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_val_macro_f1 = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            # Mixup uygulaması (genelleştirmeyi ve Macro F1'i güçlendirir)
            if np.random.rand() < MIXUP_PROB:
                lam = float(np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA))
                perm = torch.randperm(images.size(0), device=device)
                mixed_images = lam * images + (1.0 - lam) * images[perm]
                outputs = model(mixed_images)
                loss = lam * criterion(outputs, labels) + (1.0 - lam) * criterion(outputs, labels[perm])
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            ema.update(model)
            running_loss += loss.item()

        scheduler.step()

        # EMA modeli ile doğrulama
        val_labels, val_probs = predict_probs(ema.ema, val_loader, device, use_tta=False)
        val_preds = np.argmax(val_probs, axis=1)
        val_acc = float((val_labels == val_preds).mean())
        val_macro_f1 = float(f1_score(val_labels, val_preds, average="macro", zero_division=0))
        print(
            f"Epoch {epoch} | Loss: {running_loss / len(train_loader):.4f} "
            f"| Val Acc: {val_acc:.4f} | Val Macro F1: {val_macro_f1:.4f}"
        )

        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            torch.save(ema.ema.state_dict(), MODEL_SAVE_PATH)
            print(f"  -> En iyi Hibrit v4 EMA modeli kaydedildi ({MODEL_SAVE_PATH}, Macro F1: {best_val_macro_f1:.4f})")

    # En iyi v4 modeli ile 4-yönlü TTA testi
    best_v4 = build_convnext_tiny(len(CLASSES)).to(device)
    best_v4.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))

    test_labels, v4_probs = predict_probs(best_v4, test_loader, device, use_tta=True)
    v4_preds = np.argmax(v4_probs, axis=1)
    v4_acc = float((test_labels == v4_preds).mean())
    v4_macro = float(f1_score(test_labels, v4_preds, average="macro", zero_division=0))
    print(f"\n=== HİBRİT V4 (ConvNeXt-Tiny + 4x TTA) TEST SONUÇLARI | Acc: {v4_acc:.4f} | Macro F1: {v4_macro:.4f} ===")
    print(classification_report(test_labels, v4_preds, target_names=CLASSES, digits=4, zero_division=0))
    print("=== KARIŞIKLIK MATRİSİ (V4, 13 SINIF) ===")
    print(confusion_matrix(test_labels, v4_preds))

    # Varsa v3 (EfficientNet-B2) ile ağırlıklı Ensemble değerlendirmesi
    if os.path.exists(V3_MODEL_PATH):
        v3_eval_transform = transforms.Compose([
            transforms.Resize((V3_IMG_SIZE, V3_IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        v3_test_loader = DataLoader(Skin13Dataset(test_df, v3_eval_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        best_v3 = build_efficientnet_b2(len(CLASSES)).to(device)
        best_v3.load_state_dict(torch.load(V3_MODEL_PATH, map_location=device))
        _, v3_probs = predict_probs(best_v3, v3_test_loader, device, use_tta=True)

        ens_probs = 0.45 * v3_probs + 0.55 * v4_probs
        ens_preds = np.argmax(ens_probs, axis=1)
        ens_acc = float((test_labels == ens_preds).mean())
        ens_macro = float(f1_score(test_labels, ens_preds, average="macro", zero_division=0))
        print(f"\n=== ENSEMBLE (0.45×v3 EfficientNet-B2 + 0.55×v4 ConvNeXt-Tiny, 4x TTA) | Acc: {ens_acc:.4f} | Macro F1: {ens_macro:.4f} ===")
        print(classification_report(test_labels, ens_preds, target_names=CLASSES, digits=4, zero_division=0))


if __name__ == "__main__":
    main()
