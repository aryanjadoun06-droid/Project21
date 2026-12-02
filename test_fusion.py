
from modules.email_analyzer import analyze_email
from modules.url_analyzer import analyze_url
from modules.vision_analyzer import analyze_screenshot
from modules.fusion_engine import calculate_fusion_risk


# ======================================
# INPUTS
# ======================================

subject = "Urgent: Verify Your Account"
body = """
Your account has been temporarily suspended.
Click the link below to verify your password immediately.
"""

url = "http://secure-account-verify.example.com/login"

screenshot_path = "screenshots/test_website.png"


# ======================================
# INDIVIDUAL ANALYSIS
# ======================================

print("\n===== EMAIL ANALYSIS =====")

email_result = analyze_email(subject, body)
print(email_result)


print("\n===== URL ANALYSIS =====")

url_result = analyze_url(url)
print(url_result)


print("\n===== VISION ANALYSIS =====")

vision_result = analyze_screenshot(screenshot_path)
print(vision_result)


# ======================================
# MULTIMODAL FUSION
# ======================================

print("\n===== MULTIMODAL FUSION =====")

fusion_result = calculate_fusion_risk(
    email_result=email_result,
    url_result=url_result,
    vision_result=vision_result
)

for key, value in fusion_result.items():
    print(f"{key}: {value}")
