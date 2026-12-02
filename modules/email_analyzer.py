
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "nlp"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))

model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_PATH)
)

model.to(device)
model.eval()


def analyze_email(subject: str, body: str):
    text = f"Subject: {subject}\nBody: {body}"

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=256,
        padding=True
    )

    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    phishing_probability = probabilities[1].item()
    legitimate_probability = probabilities[0].item()

    prediction = (
        "PHISHING" if phishing_probability >= 0.5
        else "LEGITIMATE"
    )

    return {
        "prediction": prediction,
        "phishing_probability": round(phishing_probability, 4),
        "legitimate_probability": round(legitimate_probability, 4),
        "device": str(device)
    }
