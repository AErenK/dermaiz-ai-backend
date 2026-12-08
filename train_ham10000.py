import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm

DATA_DIR = "data/ham10000"
METADATA_PATH = os.path.join(DATA_DIR, "HAM10000_metadata.csv")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
MODEL_SAVE_PATH = "ham10000_efficientnet_b0.pth"

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

BATCH_SIZE = 32
EPOCHS = 12
LR = 3e-4
SEED = 42


class HAM10000Dataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(IMAGES_DIR, f"{row['image_id']}.jpg")
        image = Image.open(img_path).convert("RGB")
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
    # Aynı lesion_id yalnızca tek bir kümede yer alır (veri sızıntısı önlenir)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_idx, temp_idx = next(gss1.split(df, df["dx"], groups=df["lesion_id"]))
    train_df = df.iloc[train_idx].copy()
    temp_df = df.iloc[temp_idx].copy()

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    val_idx, test_idx = next(gss2.split(temp_df, temp_df["dx"], groups=temp_df["lesion_id"]))
    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()
    return train_df, val_df, test_df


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

    df = pd.read_csv(METADATA_PATH)
    df = df[df["dx"].isin(CLASSES)].copy()

    train_df, val_df, test_df = split_without_leakage(df)
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # Yalnızca eğitim verisinde veri artırma (data augmentation)
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_loader = DataLoader(HAM10000Dataset(train_df, train_transform), batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(HAM10000Dataset(val_df, eval_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    test_loader = DataLoader(HAM10000Dataset(test_df, eval_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    device = get_device()
    print(f"Kullanılan cihaz: {device}")

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    model = model.to(device)

    # Sınıf dengesizliği için ağırlıklı kayıp fonksiyonu
    counts = train_df["dx"].value_counts()
    weights = torch.tensor([len(train_df) / (len(CLASSES) * counts[c]) for c in CLASSES], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    best_val_acc = 0.0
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

        val_labels, val_preds = evaluate(model, val_loader, device)
        val_acc = float((val_labels == val_preds).mean())
        print(f"Epoch {epoch} | Loss: {running_loss / len(train_loader):.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"  -> En iyi model kaydedildi ({MODEL_SAVE_PATH})")

    # Test kümesi değerlendirmesi (Rapor metrikleri)
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
    test_labels, test_preds = evaluate(model, test_loader, device)

    print("\n--- TEST SONUÇLARI (Sınıf Bazında Duyarlılık & F1) ---")
    print(classification_report(test_labels, test_preds, target_names=CLASSES, digits=4))
    print("--- KARIŞIKLIK MATRİSİ ---")
    print(confusion_matrix(test_labels, test_preds))


if __name__ == "__main__":
    main()
