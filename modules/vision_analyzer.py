
from pathlib import Path
import cv2
import pytesseract
from ultralytics import YOLO

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "vision" / "yolov8n.pt"

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

# Load YOLO model
model = YOLO(str(MODEL_PATH))


# ==========================================
# 2. SUSPICIOUS KEYWORDS
# ==========================================

SUSPICIOUS_KEYWORDS = [
    "login",
    "sign in",
    "password",
    "verify your account",
    "confirm your identity",
    "account suspended",
    "security alert",
    "bank account",
    "credit card",
    "one time password",
    "otp",
    "username",
    "authentication",
    "update payment"
]


# ==========================================
# 3. SCREENSHOT ANALYZER
# ==========================================

def analyze_screenshot(image_path):

    image_path = Path(image_path)

    # Check screenshot
    if not image_path.exists():
        return {
            "error": f"Screenshot not found: {image_path}"
        }

    image = cv2.imread(str(image_path))

    if image is None:
        return {
            "error": "Unable to read screenshot image"
        }

    # ======================================
    # YOLO OBJECT DETECTION
    # ======================================

    results = model.predict(
        source=image,
        conf=0.25,
        verbose=False
    )

    detected_objects = []

    for result in results:
        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            detected_objects.append({
                "object": model.names[class_id],
                "confidence": round(confidence, 3)
            })

    # ======================================
    # OCR TEXT EXTRACTION
    # ======================================

    extracted_text = pytesseract.image_to_string(
        image,
        config="--psm 11"
    )

    normalized_text = extracted_text.lower()

    # ======================================
    # KEYWORD DETECTION
    # ======================================

    matched_keywords = [
        keyword
        for keyword in SUSPICIOUS_KEYWORDS
        if keyword in normalized_text
    ]

    # ======================================
    # RISK SCORING
    # ======================================

    risk_score = 0
    findings = []

    # Password indicator
    if "password" in normalized_text:
        risk_score += 20
        findings.append("Password-related text detected")

    # Username indicator
    if "username" in normalized_text:
        risk_score += 10
        findings.append("Username-related text detected")

    # Urgency and social engineering indicators
    urgent_phrases = [
        "verify your account",
        "account suspended",
        "account will be closed",
        "immediate action required",
        "unusual activity detected",
        "confirm your identity"
    ]

    matched_urgent = [
        phrase
        for phrase in urgent_phrases
        if phrase in normalized_text
    ]

    if matched_urgent:
        risk_score += 25
        findings.extend(matched_urgent)

    # OTP indicator
    if (
        "otp" in normalized_text
        or "one time password" in normalized_text
    ):
        risk_score += 20
        findings.append("OTP-related text detected")

    # Payment-related indicators
    payment_phrases = [
        "update payment",
        "payment verification",
        "card details",
        "enter your card number"
    ]

    matched_payment = [
        phrase
        for phrase in payment_phrases
        if phrase in normalized_text
    ]

    if matched_payment:
        risk_score += 15
        findings.extend(matched_payment)

    risk_score = min(risk_score, 100)

    # ======================================
    # RISK CLASSIFICATION
    # ======================================

    if risk_score >= 60:
        risk_level = "HIGH"

    elif risk_score >= 30:
        risk_level = "MEDIUM"

    else:
        risk_level = "LOW"

    # ======================================
    # FINAL RESULT
    # ======================================

    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "extracted_text": extracted_text.strip(),
        "matched_keywords": matched_keywords,
        "findings": findings,
        "detected_objects": detected_objects,
        "objects_count": len(detected_objects),
        "ocr_status": "SUCCESS"
    }
