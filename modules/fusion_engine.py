
import math


def calculate_fusion_risk(
    email_result=None,
    url_result=None,
    vision_result=None
):
    """
    Combines Email, URL and Screenshot risk scores.

    Base weights:
    Email NLP       : 50%
    URL Intelligence: 25%
    Vision OCR      : 25%

    Available signals are normalized dynamically.
    """

    signals = []

    # ======================================
    # 1. EMAIL NLP SIGNAL
    # ======================================

    if email_result and not email_result.get("error"):

        probability = email_result.get("phishing_probability")

        if probability is not None:
            score = float(probability) * 100

            if math.isfinite(score) and 0 <= score <= 100:
                signals.append({
                    "source": "Email NLP",
                    "score": score,
                    "base_weight": 0.50
                })

    # ======================================
    # 2. URL INTELLIGENCE SIGNAL
    # ======================================

    if url_result and not url_result.get("error"):

        score = url_result.get("risk_score")

        if score is not None:
            score = float(score)

            if math.isfinite(score) and 0 <= score <= 100:
                signals.append({
                    "source": "URL Intelligence",
                    "score": score,
                    "base_weight": 0.25
                })

    # ======================================
    # 3. VISION ANALYSIS SIGNAL
    # ======================================

    if vision_result and not vision_result.get("error"):

        score = vision_result.get("risk_score")

        if score is not None:
            score = float(score)

            if math.isfinite(score) and 0 <= score <= 100:
                signals.append({
                    "source": "Vision Analysis",
                    "score": score,
                    "base_weight": 0.25
                })

    # ======================================
    # 4. CHECK AVAILABLE SIGNALS
    # ======================================

    if not signals:
        return {
            "error": "No valid analysis signals available"
        }

    # ======================================
    # 5. DYNAMIC WEIGHT NORMALIZATION
    # ======================================

    total_weight = sum(
        signal["base_weight"] for signal in signals
    )

    final_score = sum(
        signal["score"] * signal["base_weight"]
        for signal in signals
    ) / total_weight

    final_score = round(final_score, 2)

    # Calculate effective weights
    for signal in signals:
        signal["effective_weight"] = round(
            signal["base_weight"] / total_weight,
            4
        )

        signal["score"] = round(signal["score"], 2)

    # ======================================
    # 6. FINAL RISK CLASSIFICATION
    # ======================================

    if final_score >= 70:
        risk_level = "HIGH"

    elif final_score >= 35:
        risk_level = "MEDIUM"

    else:
        risk_level = "LOW"

    # ======================================
    # 7. FINAL RESULT
    # ======================================

    return {
        "final_risk_score": final_score,
        "risk_level": risk_level,
        "signals_used": signals,
        "message": (
            "Potential phishing threat detected"
            if risk_level == "HIGH"
            else "Manual security review recommended"
            if risk_level == "MEDIUM"
            else "No strong phishing indicators detected"
        ),
        "analysis_count": len(signals)
    }
