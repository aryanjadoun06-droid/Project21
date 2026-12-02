
from pathlib import Path
import tempfile

from fastapi import FastAPI, Form, File, UploadFile, HTTPException

from modules.email_analyzer import analyze_email
from modules.url_analyzer import analyze_url
from modules.vision_analyzer import analyze_screenshot
from modules.fusion_engine import calculate_fusion_risk
from modules.llm_explainer import generate_threat_explanation


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Project 21 - Phishing Detection API",
    description="Multimodal AI Brand Spoofing and Credential Harvesting Detection Engine",
    version="1.0.0"
)


# ==========================================
# HOME ENDPOINT
# ==========================================

@app.get("/")
def home():
    return {
        "project": "Project 21",
        "status": "Running",
        "modules": [
            "DistilBERT Email Analyzer",
            "URL Intelligence",
            "YOLO + OCR Vision Analyzer",
            "Multimodal Fusion Engine",
            "Qwen3 AI Analyst Explanation"
        ]
    }


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health():
    return {"status": "healthy"}


# ==========================================
# MULTIMODAL ANALYSIS ENDPOINT
# ==========================================

@app.post("/analyze")
async def analyze(
    subject: str = Form(default=""),
    body: str = Form(default=""),
    url: str = Form(default=""),
    screenshot: UploadFile | None = File(default=None)
):

    email_result = None
    url_result = None
    vision_result = None

    # ======================================
    # 1. EMAIL ANALYSIS - DISTILBERT
    # ======================================

    if subject.strip() or body.strip():
        email_result = analyze_email(subject, body)

    # ======================================
    # 2. URL ANALYSIS
    # ======================================

    if url.strip():
        url_result = analyze_url(url.strip())

    # ======================================
    # 3. SCREENSHOT ANALYSIS - YOLO + OCR
    # ======================================

    if screenshot is not None:

        allowed_extensions = {
            ".png", ".jpg", ".jpeg", ".webp", ".bmp"
        }

        extension = Path(screenshot.filename or "").suffix.lower()

        if extension not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail="Unsupported image format"
            )

        if screenshot.content_type and not screenshot.content_type.startswith("image/"):
            raise HTTPException(
                status_code=400,
                detail="Uploaded file must be an image"
            )

        image_bytes = await screenshot.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="Uploaded screenshot is empty"
            )

        if len(image_bytes) > 10 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Image size must be under 10 MB"
            )

        temp_path = None

        try:
            with tempfile.NamedTemporaryFile(
                suffix=extension,
                delete=False
            ) as temp_file:

                temp_file.write(image_bytes)
                temp_path = temp_file.name

            vision_result = analyze_screenshot(temp_path)

        finally:
            if temp_path and Path(temp_path).exists():
                Path(temp_path).unlink()

        if vision_result and vision_result.get("error"):
            raise HTTPException(
                status_code=400,
                detail=vision_result["error"]
            )

    # ======================================
    # 4. MULTIMODAL FUSION ENGINE
    # ======================================

    fusion_result = calculate_fusion_risk(
        email_result=email_result,
        url_result=url_result,
        vision_result=vision_result
    )

    if fusion_result.get("error"):
        raise HTTPException(
            status_code=400,
            detail="Provide at least one valid input: email, URL or screenshot"
        )

    # ======================================
    # 5. QWEN3 AI ANALYST EXPLANATION
    # ======================================

    llm_result = generate_threat_explanation(
        email_result=email_result,
        url_result=url_result,
        vision_result=vision_result,
        fusion_result=fusion_result
    )

    # ======================================
    # 6. FINAL API RESPONSE
    # ======================================

    return {
        "project": "Project 21",

        "email_analysis": email_result,

        "url_analysis": url_result,

        "vision_analysis": vision_result,

        "fusion_analysis": fusion_result,

        "llm_explanation": llm_result
    }
