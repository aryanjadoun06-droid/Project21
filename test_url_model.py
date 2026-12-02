
from modules.url_analyzer import analyze_url

test_urls = [
    "http://192.168.1.10/login/verify",
    "https://www.google.com",
    "http://secure-account-verify.example.com/login"
]

for url in test_urls:
    result = analyze_url(url)

    print("\nURL:", url)
    print("Domain:", result.get("domain"))
    print("Risk Score:", result.get("risk_score"))
    print("Risk Level:", result.get("risk_level"))
    print("Findings:", result.get("findings"))
