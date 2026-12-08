import os
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader
from torchvision import models, transforms

from main import CLASSES, TEMPERATURE, check_image_quality
from train_ham10000 import DATA_DIR, IMAGES_DIR, METADATA_PATH, MODEL_SAVE_PATH, HAM10000Dataset, get_device, split_without_leakage


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(labels)) * abs(np.mean(accuracies[mask]) - np.mean(confidences[mask]))
    return float(ece)


def run_model_and_calibration_eval():
    if not os.path.exists(METADATA_PATH):
        print(f"Uyarı: {METADATA_PATH} bulunamadı, model testi atlandı.")
        return

    df = pd.read_csv(METADATA_PATH)
    df = df[df["dx"].isin(CLASSES)].copy()
    _, _, test_df = split_without_leakage(df)

    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    test_loader = DataLoader(HAM10000Dataset(test_df, eval_transform), batch_size=32, shuffle=False)

    device = get_device()
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
    model.to(device).eval()

    all_logits, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images.to(device)).cpu().numpy()
            all_logits.append(logits)
            all_labels.append(labels.numpy())

    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    raw_probs = torch.softmax(torch.tensor(logits), dim=1).numpy()
    cal_probs = torch.softmax(torch.tensor(logits) / TEMPERATURE, dim=1).numpy()
    preds = np.argmax(cal_probs, axis=1)

    print("=== 1. HAM10000 TEST METRİKLERİ ===")
    print(classification_report(labels, preds, target_names=CLASSES, digits=4))
    print("=== KARIŞIKLIK MATRİSİ ===")
    print(confusion_matrix(labels, preds))
    print(f"ECE (Ham): {expected_calibration_error(raw_probs, labels):.4f}")
    print(f"ECE (Temperature Scaled T={TEMPERATURE}): {expected_calibration_error(cal_probs, labels):.4f}")

    # Kalite filtresi kaçınma oranı testi
    rejected = 0
    for img_id in test_df["image_id"].tolist():
        bgr = cv2.imread(os.path.join(IMAGES_DIR, f"{img_id}.jpg"))
        if bgr is not None:
            ok, _ = check_image_quality(bgr)
            if not ok:
                rejected += 1
    print(f"Kalite Filtresi Reddetme Oranı (Test Seti): {rejected}/{len(test_df)} (%{100 * rejected / len(test_df):.2f})")


def run_triage_scenario_comparison():
    """TriageEngine kurallarını 10 örnek senaryoda Yaklaşım 1 vs. Yaklaşım 2 olarak karşılaştırır."""
    high_risk = {"mel", "bcc", "akiec"}
    mod_risk = {"bkl", "df", "vasc"}

    scenarios = [
        ("S1: Kanamalı ve büyüyen koyu ben", "nv", 0.72, True, True, True, "Boyut artışı, Renk koyulaşması", "Yüksek"),
        ("S2: Aile öykülü şüpheli melanom", "mel", 0.81, True, False, True, "Şekil asimetrisi", "Yüksek"),
        ("S3: Sıradan ben, belirti yok", "nv", 0.89, True, False, False, "Belirgin değişim yok", "Düşük"),
        ("S4: Hızla büyüyen bkl lezyon", "bkl", 0.65, True, False, False, "Boyut artışı / büyüme", "Yüksek"),
        ("S5: Kaşıntılı güneş lekesi", "akiec", 0.58, True, False, False, "Kaşıntı eşlik ediyor", "Yüksek"),
        ("S6: Kanamalı damar lezyonu", "vasc", 0.77, True, True, False, "Kanama bildirildi", "Yüksek"),
        ("S7: Stabil dermatofibrom", "df", 0.74, True, False, False, "Belirgin değişim yok", "Orta"),
        ("S8: Düşük kaliteli bulanık görsel", "nv", 0.90, False, False, False, "Belirgin değişim yok", "Orta"),
        ("S9: Yüzde iyileşmeyen yara (bcc)", "bcc", 0.67, True, True, False, "Kabuklanma", "Yüksek"),
        ("S10: Sınır düzensizliği olan ben", "nv", 0.61, True, False, False, "Sınır düzensizliği, renk değişimi", "Orta"),
    ]

    print("\n=== 2. YAKLAŞIM 1 vs. YAKLAŞIM 2 TRİYAJ KARŞILAŞTIRMASI ===")
    print(f"{'Senaryo':<36} | {'Yaklaşım 1':<12} | {'Yaklaşım 2':<12} | {'Referans'}")
    print("-" * 80)
    for title, pred, conf, q_ok, bleed, fam, changes, ref in scenarios:
        if not q_ok:
            p1 = "Belirsiz"
        elif pred in high_risk and conf >= 0.50:
            p1 = "Yüksek"
        elif pred in high_risk or pred in mod_risk:
            p1 = "Orta"
        else:
            p1 = "Düşük"

        suspicious = any(k in changes.lower() for k in ["büyü", "koyulaş", "renk", "şekil", "asimetri", "kabuk"])
        if not q_ok:
            p2 = "Orta"
        elif p1 == "Yüksek" or bleed or (p1 == "Orta" and (suspicious or fam)):
            p2 = "Yüksek"
        elif suspicious or fam or p1 == "Orta":
            p2 = "Orta"
        else:
            p2 = "Düşük"

        print(f"{title:<36} | {p1:<12} | {p2:<12} | {ref}")


if __name__ == "__main__":
    run_model_and_calibration_eval()
    run_triage_scenario_comparison()
