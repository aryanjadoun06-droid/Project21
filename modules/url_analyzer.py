
import re
import ipaddress
from urllib.parse import urlparse, unquote

SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co",
    "is.gd", "cutt.ly", "rb.gy", "shorturl.at"
}

SUSPICIOUS_WORDS = {
    "login", "verify", "update", "secure",
    "account", "password", "banking",
    "signin", "confirm", "wallet"
}


def analyze_url(url):

    if not url or not isinstance(url, str):
        return {"error": "Please provide a valid URL"}

    url = url.strip()

    if not re.match(r"^https?://", url, re.I):
        url = "http://" + url

    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()

    if not hostname:
        return {"error": "Invalid URL or hostname"}

    score = 0
    findings = []

    # 1. IP address check
    is_ip_address = False

    try:
        ipaddress.ip_address(hostname)
        is_ip_address = True
        score += 25
        findings.append("URL uses an IP address instead of a domain")
    except ValueError:
        pass

    # 2. HTTPS check
    if parsed.scheme != "https":
        score += 10
        findings.append("URL does not use HTTPS")

    # 3. URL shortener check
    if hostname in SHORTENERS:
        score += 20
        findings.append("URL uses a known shortening service")

    # 4. Suspicious keywords
    decoded_url = unquote(url).lower()

    found_words = [
        word for word in SUSPICIOUS_WORDS
        if word in decoded_url
    ]

    if found_words:
        score += min(20, len(found_words) * 5)
        findings.append(
            "Suspicious keywords: " + ", ".join(found_words)
        )

    # 5. Excessive subdomains
    if not is_ip_address and len(hostname.split(".")) > 3:
        score += 15
        findings.append("Unusually many subdomains")

    # 6. Excessive URL length
    if len(url) > 100:
        score += 10
        findings.append("Unusually long URL")

    # 7. @ symbol check
    if "@" in parsed.netloc:
        score += 20
        findings.append("URL contains an @ symbol")

    score = min(score, 100)

    if score >= 50:
        risk = "HIGH"
    elif score >= 25:
        risk = "MEDIUM"
    else:
        risk = "LOW"

    return {
        "url": url,
        "domain": hostname,
        "risk_score": score,
        "risk_level": risk,
        "findings": findings
    }
