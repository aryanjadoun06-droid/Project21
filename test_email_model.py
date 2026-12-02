
from modules.email_analyzer import analyze_email

result = analyze_email(
    subject="Urgent: Verify Your Account",
    body="Your account will be suspended. Click here immediately to verify your password."
)

print("\nEMAIL ANALYSIS RESULT")
print("---------------------")
print("Prediction:", result["prediction"])
print("Phishing Probability:", result["phishing_probability"])
print("Legitimate Probability:", result["legitimate_probability"])
print("Device:", result["device"])
