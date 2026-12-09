import math
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision import models, transforms

from main import CLASSES, MODEL_PATH, TEMPERATURE, check_image_quality
from train_hybrid_v3 import IMG_SIZE, Skin13Dataset, get_device, load_all_splits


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


def exact_mcnemar_test(y1_correct: list[bool], y2_correct: list[bool]) -> dict:
    """Eşleştirilmiş kategorik veriler için McNemar (Edwards düzeltmeli ki-kare + kesin binom p-değeri)."""
    n11 = sum(1 for a, b in zip(y1_correct, y2_correct) if a and b)
    n10 = sum(1 for a, b in zip(y1_correct, y2_correct) if a and not b)
    n01 = sum(1 for a, b in zip(y1_correct, y2_correct) if not a and b)
    n00 = sum(1 for a, b in zip(y1_correct, y2_correct) if not a and not b)
    n_disc = n10 + n01
    if n_disc == 0:
        chi2 = 0.0
        p_exact = 1.0
    else:
        chi2 = ((abs(n01 - n10) - 1) ** 2) / n_disc if abs(n01 - n10) >= 1 else 0.0
        k = min(n01, n10)
        tail = sum(math.comb(n_disc, i) * (0.5 ** n_disc) for i in range(0, k + 1))
        p_exact = min(1.0, 2.0 * tail)
    return {
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
        "chi2": chi2,
        "p_exact": p_exact,
    }


def run_model_and_calibration_eval():
    if not os.path.exists(MODEL_PATH):
        print(f"Uyarı: {MODEL_PATH} bulunamadı, model testi atlandı.")
        return

    _, _, test_df = load_all_splits()

    eval_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    test_loader = DataLoader(Skin13Dataset(test_df, eval_transform), batch_size=32, shuffle=False, num_workers=0)

    device = get_device()
    model = models.efficientnet_b2(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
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

    print("=== 1. HİBRİT V3 (13 SINIF) TEST METRİKLERİ ===")
    print(classification_report(labels, preds, target_names=CLASSES, digits=4, zero_division=0))
    print("=== KARIŞIKLIK MATRİSİ (13 SINIF) ===")
    print(confusion_matrix(labels, preds))
    print(f"ECE (Ham): {expected_calibration_error(raw_probs, labels):.4f}")
    print(f"ECE (Temperature Scaled T={TEMPERATURE}): {expected_calibration_error(cal_probs, labels):.4f}")

    # Kalite filtresi etki deneyi (geçen vs. reddedilen görsellerde model başarımı)
    quality_flags = []
    for path in test_df["img_path"].tolist():
        bgr = cv2.imread(path)
        if bgr is None:
            quality_flags.append(True)
        else:
            ok, _ = check_image_quality(bgr)
            quality_flags.append(ok)
    quality_mask = np.array(quality_flags, dtype=bool)
    passed_count = int(np.sum(quality_mask))
    rejected_count = int(len(quality_mask) - passed_count)

    print("\n=== 2. GÖRÜNTÜ KALİTE FİLTRESİ ETKİ DENEYİ ===")
    print(f"Kalite Filtresi Reddetme Oranı (Test Seti): {rejected_count}/{len(test_df)} (%{100 * rejected_count / len(test_df):.2f})")
    if passed_count > 0:
        acc_ok = accuracy_score(labels[quality_mask], preds[quality_mask])
        f1_ok = f1_score(labels[quality_mask], preds[quality_mask], average="macro", zero_division=0)
        print(f"Kalite Geçenler (n={passed_count}): Doğruluk = %{100 * acc_ok:.2f} | Macro F1 = {f1_ok:.4f}")
    if rejected_count > 0:
        acc_rej = accuracy_score(labels[~quality_mask], preds[~quality_mask])
        f1_rej = f1_score(labels[~quality_mask], preds[~quality_mask], average="macro", zero_division=0)
        print(f"Kalite Reddedilenler (n={rejected_count}): Doğruluk = %{100 * acc_rej:.2f} | Macro F1 = {f1_rej:.4f}")


def run_triage_scenario_comparison():
    """TriageEngine kurallarını 25 örnek klinik senaryoda Yaklaşım 1 vs. Yaklaşım 2 ve McNemar testiyle karşılaştırır."""
    high_risk = {"mel", "bcc", "akiec"}
    mod_risk = {"bkl", "df", "vasc"}

    # (Senaryo, pred, conf, q_ok, bleed, itch, fam, duration, changes, referans_öncelik)
    scenarios = [
        ("S01: Kanamalı ve büyüyen koyu ben", "nv", 0.72, True, True, False, True, "1–6 ay", "Boyut artışı, Renk koyulaşması", "Yüksek"),
        ("S02: Aile öykülü şüpheli melanom", "mel", 0.81, True, False, False, True, "1–6 ay", "Şekil asimetrisi", "Yüksek"),
        ("S03: Sıradan ben, belirti yok", "nv", 0.89, True, False, False, False, "1 yıldan fazla", "Belirgin değişim yok", "Düşük"),
        ("S04: Hızla büyüyen bkl lezyon", "bkl", 0.65, True, False, False, False, "1–6 ay", "Boyut artışı / büyüme", "Yüksek"),
        ("S05: Kaşıntılı güneş lekesi", "akiec", 0.58, True, False, True, False, "6–12 ay", "Kaşıntı eşlik ediyor", "Yüksek"),
        ("S06: Kanamalı damar lezyonu", "vasc", 0.77, True, True, False, False, "1 aydan az", "Kanama bildirildi", "Yüksek"),
        ("S07: Stabil dermatofibrom", "df", 0.74, True, False, False, False, "1 yıldan fazla", "Belirgin değişim yok", "Orta"),
        ("S08: Düşük kaliteli bulanık görsel", "nv", 0.90, False, False, False, False, "1–6 ay", "Belirgin değişim yok", "Orta"),
        ("S09: Yüzde iyileşmeyen yara (bcc)", "bcc", 0.67, True, True, False, False, "6–12 ay", "Kabuklanma", "Yüksek"),
        ("S10: Sınır düzensizliği olan ben", "nv", 0.61, True, False, False, False, "1–6 ay", "Sınır düzensizliği, renk değişimi", "Orta"),
        ("S11: Hafif sivilce / akne (belirti yok)", "acne", 0.88, True, False, False, False, "1 aydan az", "Belirgin değişim yok", "Düşük"),
        ("S12: Kanamalı ve ağrılı nodüler akne", "acne", 0.71, True, True, True, False, "1–6 ay", "Kanama, ağrı", "Yüksek"),
        ("S13: Yoğun kaşıntılı egzama plağı", "eczema", 0.79, True, False, True, False, "1–6 ay", "Kızarıklık ve kaşıntı", "Orta"),
        ("S14: Stabil siğil (verruka)", "warts", 0.84, True, False, False, False, "6–12 ay", "Belirgin değişim yok", "Düşük"),
        ("S15: Kanayan ve büyüyen siğil", "warts", 0.69, True, True, False, False, "1–6 ay", "Boyut artışı, kanama", "Yüksek"),
        ("S16: Büyüyen ve kaşınan mantar şüphesi", "infectious", 0.73, True, False, True, False, "1–6 ay", "Boyut artışı / büyüme", "Orta"),
        ("S17: Uzun süreli sedef plağı (stabil)", "psoriasis", 0.82, True, False, False, False, "1 yıldan fazla", "Belirgin değişim yok", "Düşük"),
        ("S18: Normal cilt, ancak yeni kanamalı nokta", "normal", 0.64, True, True, False, False, "1 aydan az", "Kanama bildirildi", "Yüksek"),
        ("S19: Normal cilt, belirtisiz kontrol", "normal", 0.95, True, False, False, False, "1 aydan az", "Belirgin değişim yok", "Düşük"),
        ("S20: Düşük güvenle tahmin edilen melanom", "mel", 0.42, True, False, True, True, "1–6 ay", "Renk koyulaşması", "Yüksek"),
        ("S21: Aile öykülü büyüyen ben", "nv", 0.76, True, False, False, True, "6–12 ay", "Boyut artışı", "Orta"),
        ("S22: Uzun süreli kaşıntılı ben", "nv", 0.80, True, False, True, False, "1 yıldan fazla", "Belirgin değişim yok", "Orta"),
        ("S23: Karanlık fotoğrafta belirsiz lezyon", "bkl", 0.55, False, False, True, False, "1–6 ay", "Kaşıntı", "Orta"),
        ("S24: Aile öyküsü olan vasküler lezyon", "vasc", 0.75, True, False, False, True, "6–12 ay", "Belirgin değişim yok", "Yüksek"),
        ("S25: Sınır düzensizliği + bcc düşük güven", "bcc", 0.46, True, False, False, False, "6–12 ay", "Sınır düzensizliği", "Yüksek"),
    ]

    print("\n=== 3. YAKLAŞIM 1 vs. YAKLAŞIM 2 TRİYAJ KARŞILAŞTIRMASI (25 SENARYO) ===")
    print(f"{'Senaryo':<42} | {'Yaklaşım 1':<10} | {'Yaklaşım 2':<10} | {'Referans'}")
    print("-" * 82)

    y1_correct, y2_correct = [], []
    y1_undercall, y2_undercall = 0, 0
    priority_rank = {"Belirsiz": 0, "Düşük": 1, "Orta": 2, "Yüksek": 3}

    for title, pred, conf, q_ok, bleed, itch, fam, duration, changes, ref in scenarios:
        if not q_ok:
            p1 = "Belirsiz"
        elif pred in high_risk and conf >= 0.50:
            p1 = "Yüksek"
        elif pred in high_risk or pred in mod_risk:
            p1 = "Orta"
        else:
            p1 = "Düşük"

        lower = changes.lower()
        suspicious = any(k in lower for k in ["büyü", "koyulaş", "renk", "şekil", "asimetri", "sınır", "kabuk"])
        long_dur = "1 yıl" in duration

        if not q_ok:
            p2 = "Orta"
        elif p1 == "Yüksek" or bleed or (p1 == "Orta" and (suspicious or fam)):
            p2 = "Yüksek"
        elif suspicious or fam or itch or p1 == "Orta" or (long_dur and pred not in {"acne", "psoriasis", "normal"}):
            p2 = "Orta"
        else:
            p2 = "Düşük"

        y1_ok = (p1 == ref)
        y2_ok = (p2 == ref)
        y1_correct.append(y1_ok)
        y2_correct.append(y2_ok)
        if priority_rank[p1] < priority_rank[ref]:
            y1_undercall += 1
        if priority_rank[p2] < priority_rank[ref]:
            y2_undercall += 1

        print(f"{title:<42} | {p1:<10} | {p2:<10} | {ref}")

    mcn = exact_mcnemar_test(y1_correct, y2_correct)
    print("\n=== 4. İSTATİSTİKSEL ÖZET & MCNEMAR TESTİ ===")
    print(f"Yaklaşım 1 Doğru Sayısı: {sum(y1_correct)}/{len(scenarios)} (%{100 * sum(y1_correct) / len(scenarios):.1f}) | Düşük Öncelik Hatası (Undercall): {y1_undercall}")
    print(f"Yaklaşım 2 Doğru Sayısı: {sum(y2_correct)}/{len(scenarios)} (%{100 * sum(y2_correct) / len(scenarios):.1f}) | Düşük Öncelik Hatası (Undercall): {y2_undercall}")
    print(f"McNemar 2x2 Tablosu -> n11(ikisi doğru)={mcn['n11']}, n01(Y1 yanlış/Y2 doğru)={mcn['n01']}, n10(Y1 doğru/Y2 yanlış)={mcn['n10']}, n00={mcn['n00']}")
    print(f"McNemar chi2 (Edwards) = {mcn['chi2']:.4f} | Kesin İki Yönlü p-değeri = {mcn['p_exact']:.6f}")


if __name__ == "__main__":
    run_model_and_calibration_eval()
    run_triage_scenario_comparison()
