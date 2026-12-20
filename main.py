import base64
import hmac
import io
import os
import time
from collections import defaultdict, deque
import cv2
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, File, Header, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

# Decompression bomb (dev piksel) saldırılarına karşı sınır
Image.MAX_IMAGE_PIXELS = 12_000_000

MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # 8 MB
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}
RATE_LIMIT_MAX_REQ = 20
RATE_LIMIT_WINDOW_SEC = 60.0
API_SECRET_KEY = os.getenv("DERMAIZ_API_KEY", "").strip()

_ip_requests: dict[str, deque[float]] = defaultdict(deque)

app = FastAPI(title="Dermaİz Analiz Servisi")


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    return response


def _enforce_rate_limit(request: Request) -> None:
    forwarded = request.headers.get("x-forwarded-for")
    client_ip = forwarded.split(",")[0].strip() if forwarded else (request.client.host if request.client else "unknown")
    now = time.monotonic()
    bucket = _ip_requests[client_ip]
    while bucket and (now - bucket[0]) > RATE_LIMIT_WINDOW_SEC:
        bucket.popleft()
    if len(bucket) >= RATE_LIMIT_MAX_REQ:
        raise HTTPException(status_code=429, detail="Çok fazla istek gönderildi. Lütfen kısa süre sonra tekrar deneyin.")
    bucket.append(now)


@app.get("/health")
async def health():
    active = "ensemble_v3_b2_v4_convnext_tiny_13class" if model_v4 is not None else "efficientnet_b2_hybrid_v3_13class"
    return {
        "status": "ok",
        "model": active,
        "num_classes": len(CLASSES),
        "ensemble_active": model_v4 is not None,
        "ensemble_weights": {"v3_efficientnet_b2": V3_WEIGHT, "v4_convnext_tiny": V4_WEIGHT} if model_v4 is not None else None,
    }


# 13 sınıf (HAM10000 + PAD-UFES-20 + Skin22)
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc", "acne", "eczema", "infectious", "psoriasis", "warts", "normal"]
HIGH_RISK_CLASSES = {"mel", "bcc", "akiec"}

V3_MODEL_PATH = "dermaiz_hybrid_v3_13class_b2.pth"
V4_MODEL_PATH = "dermaiz_hybrid_v4_13class_convnext_tiny.pth"
V3_IMG_SIZE = 260
V4_IMG_SIZE = 288
V3_WEIGHT = 0.45
V4_WEIGHT = 0.55

# Temperature Scaling kalibrasyon katsayısı (T > 1 aşırı güvenli logitleri yumuşatır)
TEMPERATURE = 1.5
# OOD / Belirsizlik eşikleri (sivilce / kapsam dışı cilt bulguları için uyarı)
CONFIDENCE_UNCERTAIN_THRESHOLD = 0.45
ENTROPY_UNCERTAIN_THRESHOLD = 0.78

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

# v3: EfficientNet-B2 (Grad-CAM ve yüksek melanom duyarlılığı için)
model_v3 = models.efficientnet_b2(weights=None)
model_v3.classifier[1] = nn.Linear(model_v3.classifier[1].in_features, len(CLASSES))
model_v3.load_state_dict(torch.load(V3_MODEL_PATH, map_location=device))
model_v3.to(device).eval()

# v4: ConvNeXt-Tiny (varsa otomatik olarak 0.45×v3 + 0.55×v4 Ensemble aktif olur)
model_v4 = None
if os.path.exists(V4_MODEL_PATH):
    model_v4 = models.convnext_tiny(weights=None)
    model_v4.classifier[2] = nn.Linear(model_v4.classifier[2].in_features, len(CLASSES))
    model_v4.load_state_dict(torch.load(V4_MODEL_PATH, map_location=device))
    model_v4.to(device).eval()
    print(f"Ensemble aktif: {V3_WEIGHT}×v3 (EfficientNet-B2) + {V4_WEIGHT}×v4 (ConvNeXt-Tiny) | cihaz={device}")
else:
    print(f"Uyarı: {V4_MODEL_PATH} bulunamadı, yalnızca v3 (EfficientNet-B2) çalışıyor | cihaz={device}")

# Geriye dönük uyumluluk için Grad-CAM ve tekil referans
model = model_v3

preprocess_v3 = transforms.Compose([
    transforms.Resize((V3_IMG_SIZE, V3_IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
preprocess_v4 = transforms.Compose([
    transforms.Resize((V4_IMG_SIZE, V4_IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
preprocess = preprocess_v3


def check_image_quality(bgr_img: np.ndarray) -> tuple[bool, str | None]:
    # Telefon çözünürlük farklarından etkilenmemek için standart ölçekte ölçüm yap
    std_img = cv2.resize(bgr_img, (512, 512), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(std_img, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    if blur_score < 12.0:
        return False, "Fotoğraf aşırı bulanık veya odak dışı. Lütfen biraz daha net çekin."
    if brightness < 35.0:
        return False, "Ortam ışığı çok karanlık. Daha aydınlık bir ortamda çekin."
    if brightness > 235.0:
        return False, "Fotoğrafta aşırı parlama var. Işık yansımasını azaltıp yeniden çekin."
    return True, None


def extract_lesion_features(rgb_img: np.ndarray) -> dict | None:
    """
    Lezyon sınırını Otsu eşiklemesiyle çıkarıp asimetri, sınır düzensizliği
    ve renk değişkenliğini (0.0 - 1.0) yaklaşık olarak hesaplar.
    Sınır güvenilir çıkarılamazsa None döndürür.
    """
    resized = cv2.resize(rgb_img, (224, 224))
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)

    # Koyu lezyonlar için ters Otsu eşikleme
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    total_area = float(224 * 224)

    # Lezyon alanı çok küçük veya tüm kadrajı kaplıyorsa sınır güvenilir değildir
    if area < total_area * 0.03 or area > total_area * 0.85:
        return None

    # 1. Asimetri (yatay + dikey ayna farkı)
    x, y, w, h = cv2.boundingRect(largest)
    roi_mask = mask[y:y + h, x:x + w]
    if roi_mask.size == 0:
        return None
    flip_h = cv2.flip(roi_mask, 1)
    flip_v = cv2.flip(roi_mask, 0)
    asym_h = float(np.sum(roi_mask != flip_h)) / float(roi_mask.size)
    asym_v = float(np.sum(roi_mask != flip_v)) / float(roi_mask.size)
    asymmetry_score = min(1.0, (asym_h + asym_v) / 2.0 * 1.5)

    # 2. Sınır düzensizliği (kompaktlık: P^2 / (4 * pi * A))
    perimeter = float(cv2.arcLength(largest, True))
    compactness = (perimeter ** 2) / (4.0 * np.pi * area) if area > 0 else 1.0
    border_irregularity = min(1.0, max(0.0, (compactness - 1.0) / 4.0))

    # 3. Renk değişkenliği (LAB uzayında lezyon içi standart sapma)
    lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB)
    lesion_pixels = lab[mask > 0]
    if len(lesion_pixels) < 20:
        return None
    std_channels = np.std(lesion_pixels.astype(np.float32), axis=0)
    color_variation = min(1.0, float(np.mean(std_channels)) / 45.0)

    return {
        "asymmetry_score": round(asymmetry_score, 4),
        "border_irregularity": round(border_irregularity, 4),
        "color_variation": round(color_variation, 4),
    }


def compute_derma_evidence_score(
    pred_class: str,
    calibrated_conf: float,
    features: dict | None,
    is_quality_ok: bool,
) -> float | None:
    """
    Model olasılığı ve görüntü özniteliklerini birleştiren deneysel DermaEvidence Score.
    Kalite düşükse veya sınır çıkarılamadıysa skor üretmez (yanlış güven vermez).
    """
    if not is_quality_ok or features is None:
        return None
    risk_base = calibrated_conf if pred_class in HIGH_RISK_CLASSES else (1.0 - calibrated_conf) * 0.45
    morph_score = (
        0.35 * features["asymmetry_score"]
        + 0.35 * features["border_irregularity"]
        + 0.30 * features["color_variation"]
    )
    score = 0.65 * risk_base + 0.35 * morph_score
    return round(min(1.0, max(0.0, score)), 4)


def generate_gradcam_base64(input_tensor: torch.Tensor, target_class: int, orig_rgb: np.ndarray) -> str:
    activations, gradients = [], []
    target_layer = model.features[-1]

    fwd_hook = target_layer.register_forward_hook(lambda m, i, o: activations.append(o))
    bwd_hook = target_layer.register_full_backward_hook(lambda m, gi, go: gradients.append(go[0]))

    output = model(input_tensor)
    model.zero_grad()
    output[0, target_class].backward()

    fwd_hook.remove()
    bwd_hook.remove()

    acts = activations[0].detach().cpu().numpy()[0]
    grads = gradients[0].detach().cpu().numpy()[0]
    weights = np.mean(grads, axis=(1, 2))
    cam = np.maximum(np.sum(weights[:, None, None] * acts, axis=0), 0)
    cam = cv2.resize(cam, (orig_rgb.shape[1], orig_rgb.shape[0]))
    if cam.max() > 0:
        cam = cam / cam.max()

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(0.6 * orig_rgb + 0.4 * heatmap)

    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def predict_with_tta(pil_img: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
    """
    4-yönlü Test-Time Augmentation (TTA): Orijinal, yatay çevirme, dikey çevirme
    ve yatay+dikey çevirme görünümlerinin ortalama olasılığını hesaplar.
    model_v4 (ConvNeXt-Tiny) mevcutsa 0.45×v3 + 0.55×v4 Ensemble çıkarımı yapar.
    """
    variants = [
        pil_img,
        pil_img.transpose(Image.FLIP_LEFT_RIGHT),
        pil_img.transpose(Image.FLIP_TOP_BOTTOM),
        pil_img.transpose(Image.FLIP_LEFT_RIGHT).transpose(Image.FLIP_TOP_BOTTOM),
    ]
    batch_v3 = torch.stack([preprocess_v3(v) for v in variants]).to(device)
    with torch.no_grad():
        logits_v3 = model_v3(batch_v3)
        raw_v3 = torch.softmax(logits_v3, dim=1).mean(dim=0)
        cal_v3 = torch.softmax(logits_v3 / TEMPERATURE, dim=1).mean(dim=0)

        if model_v4 is not None:
            batch_v4 = torch.stack([preprocess_v4(v) for v in variants]).to(device)
            logits_v4 = model_v4(batch_v4)
            raw_v4 = torch.softmax(logits_v4, dim=1).mean(dim=0)
            cal_v4 = torch.softmax(logits_v4 / TEMPERATURE, dim=1).mean(dim=0)
            raw_probs = V3_WEIGHT * raw_v3 + V4_WEIGHT * raw_v4
            cal_probs = V3_WEIGHT * cal_v3 + V4_WEIGHT * cal_v4
        else:
            raw_probs, cal_probs = raw_v3, cal_v3
    return raw_probs, cal_probs


@app.post("/analyze")
async def analyze(
    request: Request,
    file: UploadFile = File(...),
    x_dermaiz_key: str | None = Header(default=None),
):
    _enforce_rate_limit(request)

    if API_SECRET_KEY:
        if not x_dermaiz_key or not hmac.compare_digest(x_dermaiz_key, API_SECRET_KEY):
            raise HTTPException(status_code=401, detail="Yetkisiz erişim.")

    if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail="Yalnızca JPEG, PNG veya WEBP görseller kabul edilir.")

    raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Dosya boyutu 8 MB sınırını aşıyor.")
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Boş dosya yüklenemez.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            if probe.format not in ALLOWED_PIL_FORMATS:
                raise HTTPException(status_code=400, detail="Geçersiz görsel formatı.")
            probe.verify()
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError):
        raise HTTPException(status_code=400, detail="Bozuk veya geçersiz görsel dosyası.")

    rgb_np = np.array(pil_img)
    bgr_np = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)

    is_ok, quality_msg = check_image_quality(bgr_np)
    raw_probs, cal_probs = predict_with_tta(pil_img)

    input_tensor = preprocess(pil_img).unsqueeze(0).to(device)
    input_tensor.requires_grad_(True)

    pred_idx = int(torch.argmax(cal_probs).item())
    pred_class = CLASSES[pred_idx]
    raw_confidence = float(raw_probs[pred_idx].item())
    calibrated_confidence = float(cal_probs[pred_idx].item())

    # Normalleştirilmiş Shannon entropisi (0 = tamamen emin, 1 = tamamen kararsız)
    probs_clamped = torch.clamp(cal_probs, min=1e-8)
    entropy = float(-torch.sum(probs_clamped * torch.log(probs_clamped)).item())
    norm_entropy = entropy / float(np.log(len(CLASSES)))
    is_uncertain = (
        calibrated_confidence < CONFIDENCE_UNCERTAIN_THRESHOLD
        or norm_entropy > ENTROPY_UNCERTAIN_THRESHOLD
    )
    uncertainty_msg = (
        "Görünüm mevcut 13 cilt sınıfı arasında yüksek belirsizlik taşıyor "
        "(tahriş veya kapsam dışı cilt bulgusu olabilir). Lütfen klinik değerlendirmeyi esas alın."
        if is_uncertain
        else None
    )

    features = extract_lesion_features(rgb_np) if is_ok else None
    evidence_score = compute_derma_evidence_score(
        pred_class=pred_class,
        calibrated_conf=calibrated_confidence,
        features=features,
        is_quality_ok=is_ok,
    )
    gradcam_b64 = generate_gradcam_base64(input_tensor, pred_idx, rgb_np)

    return {
        "prediction": pred_class,
        "confidence": round(calibrated_confidence, 4),
        "raw_confidence": round(raw_confidence, 4),
        "temperature": TEMPERATURE,
        "entropy": round(norm_entropy, 4),
        "is_uncertain": is_uncertain,
        "uncertainty_message": uncertainty_msg,
        "is_quality_ok": is_ok,
        "quality_message": quality_msg,
        "gradcam_base64": gradcam_b64,
        "asymmetry_score": features["asymmetry_score"] if features else None,
        "border_irregularity": features["border_irregularity"] if features else None,
        "color_variation": features["color_variation"] if features else None,
        "derma_evidence_score": evidence_score,
    }
