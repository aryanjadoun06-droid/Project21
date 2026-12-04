# PillVision AI

**On-Device Polypharmacy Multi-Pill Identification & Drug Interaction Safety Audit Engine**

PillVision AI is an offline-first FastAPI + Vanilla JavaScript web application designed to help caregivers and patients identify loose oral pills from a photograph, confirm medication candidates against a local SQLite drug catalogue, run deterministic polypharmacy safety checks, generate plain-language caregiver explanations (optional local Ollama SLM with deterministic fallback), export PDF safety reports, and synthesize offline voice summaries.

---

## System Architecture (Offline-First)

```text
Caregiver Browser (HTML5 / CSS3 / Vanilla JS)
  |
  v
FastAPI Application Server (app/main.py)
  |-- GET  /api/health                 -> Local readiness & privacy status
  |-- POST /api/detect                 -> Image validation + YOLO ONNX / Demo Contour
  |-- POST /api/drugs/match            -> Candidate mapping + manual confirmation
  |-- GET  /api/drugs, /api/drugs/{id} -> Local SQLite medication catalogue
  |-- POST /api/audit                  -> Interactions + duplicates + schedule + SLM + PDF
  |-- GET  /api/history                -> Local scan & report metadata
  |-- GET  /api/report/{report_id}     -> Downloadable ReportLab PDF report
  |-- POST /api/voice                  -> Offline pyttsx3 WAV voice summary
```

### Key Modules

- **Configuration & Security:** `app/config.py`, `app/core/security.py`, `app/core/exceptions.py`
- **Database & Repositories:** `app/core/database.py`, `app/repositories/drug_repository.py`, `app/repositories/interaction_repository.py`, `app/repositories/scan_repository.py`
- **Computer Vision:** `app/services/image_processor.py`, `app/models/detector.py`, `app/services/detection_service.py`
- **Safety Audit & Matching:** `app/services/drug_matching.py`, `app/services/interaction_checker.py`, `app/services/schedule_checker.py`
- **Local SLM & Guardrails:** `app/services/slm_service.py` (localhost Ollama `qwen2.5:1.5b` / `phi3:mini` + Pydantic schema & directive validation + deterministic fallback)
- **Reports & Voice:** `app/services/report_service.py` (ReportLab), `app/services/voice_service.py` (pyttsx3)
- **Frontend Dashboard:** `app/templates/index.html`, `app/static/css/style.css`, `app/static/js/app.js`, `app/static/js/dashboard.js`

---

## Quick Setup (Windows PowerShell)

A Python 3.12 virtual environment (`.venv`) is already configured in this workspace. To set up on a fresh machine:

1. **Create and activate a Python 3.11 / 3.12 virtual environment:**

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**

   ```powershell
   pip install -r requirements.txt
   ```

3. **Create local environment configuration (optional):**

   ```powershell
   Copy-Item .env.example .env
   ```

4. **Initialize/seed the local SQLite database (also runs automatically on server startup):**

   ```powershell
   .\.venv\Scripts\python.exe scripts\seed_database.py
   ```

5. **Run the FastAPI application server:**

   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

6. **Open in your browser:**
   - Healthcare Dashboard: `http://127.0.0.1:8000/`
   - Interactive Swagger API Docs: `http://127.0.0.1:8000/docs`
   - System Health JSON: `http://127.0.0.1:8000/api/health`

---

## Supplying Trained YOLO ONNX Weights (`best.onnx`)

PillVision AI never simulates trained YOLO predictions when weights are missing.

- Place your trained YOLOv8 Nano or YOLO11 Nano ONNX file at `app/weights/best.onnx`.
- Place the corresponding class index mapping at `app/weights/classes.json` (e.g., `{"0": "warfarin_5mg", "1": "aspirin_81mg"}`).
- You can export an Ultralytics `.pt` checkpoint using:

  ```powershell
  .\.venv\Scripts\python.exe scripts\export_yolo_onnx.py --weights path\to\best.pt --imgsz 640
  ```

- When `app/weights/best.onnx` is absent, `/api/detect` reports `model_available: false` and explains the expected model format. For UI and workflow testing without weights, you can explicitly enable **Demo Contour Segmentation Mode** (`demo_mode=true`), which runs OpenCV foreground contour segmentation and marks every detection as `demo_unidentified`.

---

## Optional Local SLM Setup (Ollama)

To enable plain-language caregiver explanations via a local Small Language Model:

1. Install Ollama locally and ensure it listens on `http://127.0.0.1:11434`.
2. Pull the preferred lightweight model:

   ```powershell
   ollama pull qwen2.5:1.5b
   ```

3. If Ollama is not running, PillVision AI automatically uses its deterministic rule-based explanation generator. Non-localhost Ollama URLs are blocked by privacy policy.

---

## Testing & CPU Benchmarking

Run the full automated Pytest suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Run the local CPU latency benchmark:

```powershell
.\.venv\Scripts\python.exe scripts\benchmark.py
```

Observed baseline on this machine (`Windows 11`, `Intel64 Family 6 Model 183 Stepping 1`, `Python 3.12.10`, synthetic `960x640` JPEG, `best.onnx` absent / OpenCV contour mode, SLM disabled):
- Image validation & preprocessing median: `4.44 ms`
- Contour segmentation median: `5.21 ms`
- End-to-end (detect + audit + PDF report) median: `19.73 ms`

---

## Limitations & Medical Disclaimer

1. **No Clinical Validation:** PillVision AI is an educational B.Tech AI/ML engineering project and is **not** a clinically validated medical device.
2. **Local Reference Scope:** The built-in SQLite catalogue (`17` reference oral medications) and `app/data/interactions.json` (`16` documented interaction pairs) are limited reference datasets. Pairs not present in `interactions.json` return `"Interaction information unavailable"` rather than assuming safety.
3. **Human Verification Required:** Visually similar tablets cannot be assumed identical. Always verify pill imprints, strengths, and drug interactions with a licensed pharmacist or physician before administering medications.
4. **Trained Weights Requirement:** Real pill classification requires supplying a domain-trained `app/weights/best.onnx` model.
