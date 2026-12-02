
from modules.vision_analyzer import analyze_screenshot

result = analyze_screenshot("screenshots/test_website.png")

print("\n===== VISION ANALYSIS =====")

for key, value in result.items():
    print(f"{key}: {value}")
