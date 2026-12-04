import hashlib
from datetime import datetime
from urllib.parse import urlparse

import pandas as pd
import requests
import streamlit as st


API_URL = "http://127.0.0.1:8000/analyze"
MAX_SCREENSHOT_BYTES = 10 * 1024 * 1024

RISK_LABELS = {
    "HIGH": ("High Risk — Be Careful", "red", ":material/warning:"),
    "MEDIUM": ("Suspicious — Check Carefully", "orange", ":material/error:"),
    "LOW": ("No Major Warning Signs Detected", "green", ":material/check_circle:"),
}


st.set_page_config(
    page_title="TrustLens | Stay Safe Before You Click",
    page_icon=":material/verified_user:",
    layout="wide",
)
st.logo(":material/verified_user:", size="large")

if "history" not in st.session_state:
    st.session_state.history = []
if "latest_result" not in st.session_state:
    st.session_state.latest_result = None
if "latest_result_signature" not in st.session_state:
    st.session_state.latest_result_signature = None


def page_intro(title, description, icon):
    st.title(title, icon=icon)
    st.write(description)


def risk_label(level):
    return RISK_LABELS.get(
        str(level).upper(),
        ("Assessment available", "blue", ":material/info:"),
    )


def current_input_signature(subject, body, url, screenshot):
    screenshot_hash = None
    if screenshot is not None:
        screenshot_hash = hashlib.sha256(screenshot.getvalue()).hexdigest()
    return (subject, body, url, screenshot_hash)


def valid_website_address(value):
    address = value.strip()
    if not address or any(character.isspace() for character in address):
        return False

    candidate = address if "://" in address else f"http://{address}"
    try:
        parsed = urlparse(candidate)
        return parsed.scheme.lower() in {"http", "https"} and bool(parsed.hostname)
    except ValueError:
        return False


def scan_error_message(status_code):
    if status_code == 413:
        return "The screenshot is too large. Choose an image under 10 MB and try again."
    if status_code == 400:
        return (
            "The service could not analyze this content. Check the website address "
            "and make sure the screenshot is a readable image."
        )
    if status_code == 422:
        return "Some scan details could not be read. Review the fields and try again."
    if status_code >= 500:
        return "The analysis service encountered a problem. Please try again shortly."
    return "The scan could not be completed. Please review your inputs and try again."


def normalized_history():
    records = []
    for item in st.session_state.history:
        level = str(item.get("risk", "")).upper()
        label, _, _ = risk_label(level)
        records.append(
            {
                "Date and time": item.get("date") or item.get("time", "—"),
                "Scan type": item.get("scan_type") or item.get("inputs", "—"),
                "Result": label,
                "Overall risk score": item.get("score", "—"),
            }
        )
    return pd.DataFrame(
        records,
        columns=["Date and time", "Scan type", "Result", "Overall risk score"],
    )


def render_module_status(data, description):
    if data is None:
        st.caption("Not checked")
        return False
    if not isinstance(data, dict) or data.get("error"):
        st.caption("Could not check this input")
        st.write(description)
        return False
    return True


def render_email_findings(email):
    st.subheader("Email safety check", icon=":material/mail:")
    if not render_module_status(
        email, "Review the email fields and run the check again."
    ):
        return

    prediction = str(email.get("prediction", "")).upper()
    phishing_probability = email.get("phishing_probability")
    if prediction == "PHISHING":
        st.badge("Suspicious patterns detected", icon=":material/warning:", color="red")
    elif prediction == "LEGITIMATE":
        st.badge("No major email warning signs detected", icon=":material/check:", color="green")
    else:
        st.badge("Email check completed", icon=":material/info:", color="blue")

    if phishing_probability is not None:
        st.metric("Email model estimate", f"{float(phishing_probability) * 100:.1f}%")
        st.caption("This estimate applies to the email only, not the overall risk score.")


def render_link_findings(url_result):
    st.subheader("Link safety check", icon=":material/link:")
    if not render_module_status(
        url_result, "Review the web address and run the check again."
    ):
        return

    label, color, icon = risk_label(url_result.get("risk_level"))
    st.badge(label, icon=icon, color=color)
    st.metric("Link indicator score", f"{url_result.get('risk_score', '—')} / 100")
    domain = url_result.get("domain")
    if domain:
        st.caption(f"Website checked: {domain}")

    findings = url_result.get("findings") or []
    if findings:
        st.write("What the link check noticed:")
        for finding in findings:
            st.markdown(f"- {finding}")
    else:
        st.caption("No heuristic warning signs were found in this link.")


def render_screenshot_findings(vision):
    st.subheader("Screenshot check", icon=":material/image_search:")
    if not render_module_status(
        vision, "Choose a PNG, JPG, JPEG, WEBP, or BMP screenshot and try again."
    ):
        return

    label, color, icon = risk_label(vision.get("risk_level"))
    st.badge(label, icon=icon, color=color)
    st.metric("Screenshot indicator score", f"{vision.get('risk_score', '—')} / 100")

    findings = vision.get("findings") or []
    if findings:
        st.write("What the screenshot check noticed:")
        for finding in findings:
            st.markdown(f"- {finding}")
    else:
        st.caption("No strong warning signs were found in the text that could be read.")

    extracted_text = vision.get("extracted_text", "")
    with st.expander("Text found in the screenshot", icon=":material/text_snippet:"):
        st.text(extracted_text or "No text was extracted from this screenshot.")


def show_analysis(result):
    fusion = result.get("fusion_analysis") or {}
    if "final_risk_score" not in fusion:
        st.error(
            "The analysis service returned an incomplete result. Please try the scan again.",
            title="Result unavailable",
        )
        return

    level = str(fusion.get("risk_level", "")).upper()
    label, color, icon = risk_label(level)
    score = float(fusion["final_risk_score"])

    st.header("Your safety report", icon=":material/assessment:")
    left, right = st.columns([1, 2])
    with left.container(border=True):
        st.caption("Overall risk assessment")
        st.badge(label, icon=icon, color=color)
        st.metric("Overall risk score", f"{score:.1f} / 100")
        st.caption("This is an assessment score, not the probability of an attack.")
    with right.container(border=True):
        st.subheader("What this means")
        summaries = {
            "HIGH": "The checks found strong warning signs in the information you shared. Pause before clicking, replying, or entering details.",
            "MEDIUM": "Some details deserve a closer look. Verify the sender or website through a trusted channel before continuing.",
            "LOW": "The checks found few major warning signs in the information you shared. A low score does not guarantee that it is safe.",
        }
        st.write(summaries.get(level, fusion.get("message", "Review the findings below.")))

    st.subheader("Checks that ran")
    email = result.get("email_analysis")
    url_result = result.get("url_analysis")
    vision = result.get("vision_analysis")
    with st.grid(3, min_column_width=250):
        with st.container(border=True, height="stretch"):
            render_email_findings(email)
        with st.container(border=True, height="stretch"):
            render_link_findings(url_result)
        with st.container(border=True, height="stretch"):
            render_screenshot_findings(vision)

    st.subheader("AI safety explanation", icon=":material/auto_awesome:")
    llm = result.get("llm_explanation") or {}
    with st.container(border=True):
        if llm.get("status") == "SUCCESS" and llm.get("explanation"):
            st.markdown(llm["explanation"])
        else:
            st.info(
                "An AI explanation was not available for this scan. The assessment and "
                "findings above are still shown."
            )

    st.subheader("What to do next", icon=":material/checklist:")
    st.markdown(
        "- Do not click suspicious links or open unexpected attachments.\n"
        "- Never share an OTP or password in response to a message.\n"
        "- Verify the sender using contact details from an official source.\n"
        "- Avoid entering payment information until you have checked the website independently."
    )
    st.caption("TrustLens can make mistakes. Use these findings as guidance, not a guarantee.")

    with st.expander("Technical details", icon=":material/tune:"):
        st.write("- Email AI Check: DistilBERT email classification")
        st.write("- Link Safety Check: heuristic URL analysis")
        st.write("- Screenshot AI Check: YOLO object detection and OCR")
        st.write("- Overall Risk Assessment: combines the available analysis signals")
        model_name = llm.get("model")
        st.write(f"- AI Safety Explanation: {model_name or 'Qwen3'}")
        if llm.get("status") != "SUCCESS" and llm.get("error"):
            st.caption(f"Explanation status: {llm['error']}")

        signals = fusion.get("signals_used") or []
        if signals:
            signal_table = pd.DataFrame(
                [
                    {
                        "Analysis module": signal.get("source", "—"),
                        "Signal score": signal.get("score", "—"),
                        "Base weight": signal.get("base_weight", "—"),
                        "Share of overall score": signal.get("effective_weight", "—"),
                    }
                    for signal in signals
                ]
            )
            st.dataframe(
                signal_table,
                hide_index=True,
                alt="Analysis scores and weights used to calculate the overall risk assessment.",
            )

        if vision and isinstance(vision, dict) and not vision.get("error"):
            objects = vision.get("detected_objects") or []
            st.caption(f"Objects detected in the screenshot: {len(objects)}")


def home_page():
    with st.container(border=True):
        st.caption("YOUR AI-POWERED DIGITAL SAFETY ASSISTANT")
        st.title("Stay Safe Before You Click.")
        st.write("Check suspicious emails, links and websites with AI in seconds.")
        if st.button(
            "Check something now",
            key="home_check_button",
            type="primary",
            icon=":material/arrow_forward:",
        ):
            st.switch_page(CHECK_PAGE)
        st.caption("A low-risk result does not guarantee that something is safe.")

    st.header("What would you like to check?")
    with st.grid(3, min_column_width=220):
        for icon, title, description in [
            (
                ":material/mail:",
                "Email safety check",
                "Look for suspicious patterns in an email subject and message.",
            ),
            (
                ":material/link:",
                "Website link check",
                "Review a web address for common warning signs.",
            ),
            (
                ":material/image_search:",
                "Screenshot check",
                "Examine visible text and objects in a website screenshot.",
            ),
        ]:
            with st.container(border=True, height="stretch"):
                st.subheader(title, icon=icon)
                st.write(description)

    st.header("How TrustLens works")
    with st.grid(3, min_column_width=220):
        steps = [
            ("1. Share", "Submit an email, a link, a screenshot, or combine them."),
            ("2. Check", "AI reviews the evidence available in your submission."),
            ("3. Review", "Get a plain-language assessment and practical next steps."),
        ]
        for title, description in steps:
            with st.container(border=True, height="stretch"):
                st.subheader(title)
                st.write(description)

    if st.session_state.history:
        st.header("This session")
        st.metric("Scans completed", len(st.session_state.history))
        st.caption("Scan history is kept in this Streamlit session only.")
        st.page_link(HISTORY_PAGE, label="View scan history", icon=":material/history:")


def check_safety_page():
    page_intro(
        "Check safety",
        "Add one or more kinds of evidence. TrustLens will check only the inputs you provide.",
        ":material/search:",
    )

    with st.grid(3, min_column_width=260, gap="medium"):
        with st.container(border=True, height="stretch"):
            st.subheader("Check an email", icon=":material/mail:")
            subject = st.text_input(
                "Email subject",
                placeholder="Example: Action needed to secure your account",
                key="scan_subject",
            )
            body = st.text_area(
                "Email message",
                placeholder="Paste the message you want to check",
                height=150,
                key="scan_body",
            )

        with st.container(border=True, height="stretch"):
            st.subheader("Check a website link", icon=":material/link:")
            url = st.text_input(
                "Website URL",
                placeholder="https://example.com/sign-in",
                key="scan_url",
            )
            st.caption("A domain such as example.com is also accepted.")

        with st.container(border=True, height="stretch"):
            st.subheader("Check a website screenshot", icon=":material/image_search:")
            screenshot = st.file_uploader(
                "Upload a website screenshot",
                type=["png", "jpg", "jpeg", "webp", "bmp"],
                max_upload_size=10,
                key="scan_screenshot",
                help="PNG, JPG, JPEG, WEBP, or BMP. Maximum size: 10 MB.",
            )
            if screenshot is not None:
                st.image(
                    screenshot,
                    width="stretch",
                    alt="Preview of the uploaded website screenshot.",
                )
            else:
                st.caption("Add a screenshot to include the visual check.")

    st.caption("You can provide an email, a link, a screenshot, or any combination.")
    submitted = st.button(
        "Check safety",
        key="run_safety_check",
        type="primary",
        icon=":material/shield_with_heart:",
        width="stretch",
    )

    signature = current_input_signature(subject, body, url, screenshot)
    if submitted:
        if not subject.strip() and not body.strip() and not url.strip() and screenshot is None:
            st.warning(
                "Add an email, a website link, or a screenshot before starting the check.",
                title="Nothing to check yet",
            )
        elif url.strip() and not valid_website_address(url):
            st.warning(
                "Enter a valid website address, such as example.com or https://example.com.",
                title="Check the website address",
            )
        elif screenshot is not None and len(screenshot.getvalue()) > MAX_SCREENSHOT_BYTES:
            st.warning(
                "Choose a screenshot under 10 MB and try again.",
                title="Screenshot is too large",
            )
        else:
            payload = {"subject": subject, "body": body, "url": url}
            files = None
            if screenshot is not None:
                files = {
                    "screenshot": (
                        screenshot.name,
                        screenshot.getvalue(),
                        screenshot.type or "image/png",
                    )
                }

            try:
                with st.spinner("Checking the information you shared…"):
                    response = requests.post(
                        API_URL,
                        data=payload,
                        files=files,
                        timeout=180,
                    )

                if response.status_code != 200:
                    st.error(
                        scan_error_message(response.status_code),
                        title="Check could not be completed",
                    )
                else:
                    result = response.json()
                    fusion = result.get("fusion_analysis") or {}
                    if "final_risk_score" not in fusion:
                        st.error(
                            "The analysis service returned an incomplete result. Please try again.",
                            title="Result unavailable",
                        )
                    else:
                        st.session_state.latest_result = result
                        st.session_state.latest_result_signature = signature
                        input_types = []
                        if subject.strip() or body.strip():
                            input_types.append("Email")
                        if url.strip():
                            input_types.append("Website link")
                        if screenshot is not None:
                            input_types.append("Screenshot")
                        st.session_state.history.insert(
                            0,
                            {
                                "date": datetime.now().strftime("%d %b %Y, %I:%M %p"),
                                "risk": str(fusion.get("risk_level", "")).upper(),
                                "score": fusion.get("final_risk_score", "—"),
                                "scan_type": " + ".join(input_types),
                            },
                        )
                        st.success("Your safety report is ready.", icon=":material/check_circle:")
            except requests.exceptions.ConnectionError:
                st.error(
                    "TrustLens could not connect to the analysis service. Make sure the FastAPI backend is running, then try again.",
                    title="Analysis service unavailable",
                )
            except requests.exceptions.Timeout:
                st.error(
                    "The check took too long to finish. Please try again.",
                    title="Check timed out",
                )
            except requests.exceptions.RequestException:
                st.error(
                    "The analysis service could not complete the request. Please try again.",
                    title="Check could not be completed",
                )
            except Exception:
                st.error(
                    "Something unexpected interrupted the check. Review your inputs and try again.",
                    title="Check could not be completed",
                )

    latest_result = st.session_state.latest_result
    if latest_result and st.session_state.latest_result_signature == signature:
        show_analysis(latest_result)
    elif latest_result:
        st.info("Your inputs have changed since the last check. Run the check again for an updated report.")


def scan_history_page():
    page_intro(
        "Scan history",
        "Review the checks recorded during this Streamlit session.",
        ":material/history:",
    )
    if not st.session_state.history:
        st.info("No scans are recorded in this session yet.")
        st.page_link(CHECK_PAGE, label="Check something now", icon=":material/arrow_forward:")
        return

    history = normalized_history()
    st.dataframe(
        history,
        hide_index=True,
        alt="Scans from this session, with their date, input types, result, and overall risk score.",
    )
    st.download_button(
        "Download scan history CSV",
        data=history.to_csv(index=False).encode("utf-8"),
        file_name="trustlens_scan_history.csv",
        mime="text/csv",
        icon=":material/download:",
    )
    st.caption("History is kept in this session and is not permanent storage.")
    if st.button("Clear session history", icon=":material/delete:"):
        st.session_state.history = []
        st.rerun()


def how_it_works_page():
    page_intro(
        "How it works",
        "TrustLens checks the evidence you choose to share and explains the result in everyday language.",
        ":material/lightbulb:",
    )
    with st.grid(2, min_column_width=260):
        with st.container(border=True, height="stretch"):
            st.subheader("Email messages", icon=":material/mail:")
            st.write("AI looks for patterns in the subject and message that may be associated with phishing.")
        with st.container(border=True, height="stretch"):
            st.subheader("Website links", icon=":material/link:")
            st.write("Link analysis reviews the address for common warning signs, such as unusual structure or insecure connections.")
        with st.container(border=True, height="stretch"):
            st.subheader("Website screenshots", icon=":material/image_search:")
            st.write("Screenshot analysis reads visible text and identifies general objects in the image.")
        with st.container(border=True, height="stretch"):
            st.subheader("Overall risk assessment", icon=":material/assessment:")
            st.write("Available signals are combined into one risk score. The score is an assessment index, not a calibrated probability.")
        with st.container(border=True, height="stretch"):
            st.subheader("AI safety explanation", icon=":material/auto_awesome:")
            st.write("An AI-generated report summarizes the evidence that was available for the check.")

    st.header("What to keep in mind")
    st.warning(
        "AI checks can produce false positives and false negatives. A low-risk result does not guarantee that a message or website is safe.",
        icon=":material/info:",
    )
    st.markdown(
        "- Link analysis uses heuristics; it does not query a full domain reputation service.\n"
        "- Screenshot object detection uses a general-purpose model, not a phishing-specific logo detector.\n"
        "- A screenshot only shows what was visible in that image; it cannot confirm how a live website behaves.\n"
        "- The assessment can only use the information included in your submission."
    )


def about_page():
    page_intro(
        "About TrustLens",
        "Your AI-powered digital safety assistant.",
        ":material/verified_user:",
    )
    with st.container(border=True):
        st.subheader("Stay Safe Before You Click.")
        st.write(
            "TrustLens helps people review suspicious emails, website links, and website screenshots without needing cybersecurity expertise. "
            "It brings the available checks together and offers practical next steps."
        )
    st.header("Use it as a guide")
    st.write(
        "TrustLens is an AI-assisted screening tool. It does not block websites, verify identities, or guarantee that content is safe. "
        "When something feels unusual, confirm it through the organization’s official website or contact details."
    )
    st.caption("Scan history is available for the current session only.")


HOME_PAGE = st.Page(
    home_page,
    title="Home",
    icon=":material/home:",
    url_path="home",
    default=True,
    help="Start here to check a suspicious email, link, or screenshot and see how TrustLens works.",
)
CHECK_PAGE = st.Page(
    check_safety_page,
    title="Check safety",
    icon=":material/search:",
    url_path="check-safety",
    help="Submit one or more inputs and receive an overall assessment with findings and next steps.",
)
HISTORY_PAGE = st.Page(
    scan_history_page,
    title="Scan history",
    icon=":material/history:",
    url_path="scan-history",
    help="Review and export scans recorded during this session.",
)
HOW_PAGE = st.Page(
    how_it_works_page,
    title="How it works",
    icon=":material/lightbulb:",
    url_path="how-it-works",
    help="Learn what each check examines and understand the tool’s limitations.",
)
ABOUT_PAGE = st.Page(
    about_page,
    title="About TrustLens",
    icon=":material/verified_user:",
    url_path="about-trustlens",
    help="Learn what TrustLens is designed to do and how to interpret its results.",
)

page = st.navigation(
    [HOME_PAGE, CHECK_PAGE, HISTORY_PAGE, HOW_PAGE, ABOUT_PAGE],
    position="sidebar",
    expanded=True,
)
with st.sidebar:
    st.markdown("### TrustLens")
    st.caption("Stay safe before you click.")
    st.caption("AI-powered digital safety assistant")
    st.markdown("---")
    st.caption("A low-risk result is not a guarantee of safety.")

page.run()
