
import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime

# ---------------- CONFIGURATION ----------------

API_URL = "http://127.0.0.1:8000/analyze"

st.set_page_config(
    page_title="Project 21 | Security Operations",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "history" not in st.session_state:
    st.session_state.history = []

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #0b1120;
    color: #e5eaf3;
}

[data-testid="stSidebar"] {
    background: #101a2b;
    border-right: 1px solid #243249;
}

[data-testid="stSidebar"] * {
    color: #dce5f2;
}

h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    color: #edf3fc !important;
}

p, label {
    color: #b8c5d8;
}

.p21-brand {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 25px;
    font-weight: 700;
    letter-spacing: 1px;
    color: #f1f5fb;
}

.p21-subtitle {
    color: #8ea1bb;
    font-size: 12px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.p21-line {
    border-bottom: 1px solid #26364d;
    margin: 18px 0;
}

.p21-card {
    background: #121e30;
    border: 1px solid #26364d;
    border-radius: 10px;
    padding: 19px;
    min-height: 112px;
}

.p21-card-label {
    font-size: 12px;
    color: #8ea1bb;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.p21-card-value {
    font-size: 25px;
    font-weight: 700;
    color: #f2f6fc;
    margin-top: 9px;
}

.p21-muted {
    color: #8ea1bb;
    font-size: 13px;
}

.p21-section {
    background: #121e30;
    border: 1px solid #26364d;
    border-radius: 10px;
    padding: 20px;
    margin-bottom: 16px;
}

.p21-status {
    color: #71d6a2;
    font-size: 12px;
    font-weight: 600;
}

div.stButton > button {
    background: #2563a6;
    color: white;
    border: 1px solid #367bbd;
    border-radius: 7px;
    font-weight: 600;
    min-height: 43px;
}

div.stButton > button:hover {
    background: #347bc0;
    border-color: #5796d0;
    color: white;
}

.stTextInput input, .stTextArea textarea {
    background: #101a2b;
    color: #e5eaf3;
    border: 1px solid #30435e;
    border-radius: 7px;
}

[data-testid="stMetric"] {
    background: #121e30;
    border: 1px solid #26364d;
    padding: 16px;
    border-radius: 9px;
}

[data-testid="stMetricValue"] {
    color: #f2f6fc;
}

hr {
    border-color: #26364d;
}

</style>
""", unsafe_allow_html=True)


# ---------------- HELPER FUNCTIONS ----------------

def card(label, value, note=""):
    st.markdown(f"""
    <div class="p21-card">
        <div class="p21-card-label">{label}</div>
        <div class="p21-card-value">{value}</div>
        <div class="p21-muted">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def risk_gauge(score, level):
    if level == "HIGH":
        color = "#e46c6c"
    elif level == "MEDIUM":
        color = "#e5ad55"
    else:
        color = "#55c99a"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={
            "suffix": "/100",
            "font": {"size": 34, "color": "#edf3fc"}
        },
        title={
            "text": f"FINAL RISK SCORE · {level}",
            "font": {"size": 15, "color": "#aabbd0"}
        },
        gauge={
            "axis": {
                "range": [0, 100],
                "tickcolor": "#8ea1bb",
                "tickfont": {"color": "#8ea1bb"}
            },
            "bar": {"color": color, "thickness": 0.25},
            "bgcolor": "#121e30",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 35], "color": "#183b35"},
                {"range": [35, 70], "color": "#463922"},
                {"range": [70, 100], "color": "#48292e"}
            ]
        }
    ))

    fig.update_layout(
        height=270,
        margin=dict(l=25, r=25, t=65, b=15),
        paper_bgcolor="#121e30",
        font={"color": "#edf3fc"}
    )

    return fig


def show_analysis(result):
    fusion = result["fusion_analysis"]

    score = fusion["final_risk_score"]
    level = fusion["risk_level"]

    st.markdown("## Threat Assessment")

    left, right = st.columns([1, 1])

    with left:
        st.plotly_chart(
            risk_gauge(score, level),
            use_container_width=True
        )

    with right:
        st.markdown("### Assessment Summary")

        if level == "HIGH":
            st.error(f" HIGH RISK — {fusion['message']}")
        elif level == "MEDIUM":
            st.warning(f" MEDIUM RISK — {fusion['message']}")
        else:
            st.success(f" LOW RISK — {fusion['message']}")

        st.metric("Analysis signals", fusion["analysis_count"])

        st.caption(
            "The risk score is a heuristic assessment index, "
            "not a calibrated probability of an attack."
        )

    st.markdown("---")
    st.markdown("## Model Analysis")

    email = result.get("email_analysis")
    url = result.get("url_analysis")
    vision = result.get("vision_analysis")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("### Email Intelligence")
        if email:
            st.metric("Prediction", email["prediction"])
            st.metric(
                "Phishing probability",
                f"{email['phishing_probability'] * 100:.2f}%"
            )
            st.caption(f"Device: {email['device']}")
        else:
            st.info("No email input provided.")

    with c2:
        st.markdown("### URL Intelligence")
        if url:
            st.metric("URL risk score", f"{url['risk_score']}/100")
            st.write("**Risk level:**", url["risk_level"])
            st.write("**Domain:**", url["domain"])

            if url["findings"]:
                st.write("**Findings**")
                for finding in url["findings"]:
                    st.write(f"• {finding}")
            else:
                st.caption("No heuristic indicators found.")
        else:
            st.info("No URL provided.")

    with c3:
        st.markdown("### Visual Intelligence")
        if vision:
            st.metric("Vision risk score", f"{vision['risk_score']}/100")
            st.write("**Risk level:**", vision["risk_level"])
            st.write("**OCR status:**", vision["ocr_status"])

            if vision["findings"]:
                st.write("**Findings**")
                for finding in vision["findings"]:
                    st.write(f"• {finding}")
            else:
                st.caption("No strong OCR indicators found.")
        else:
            st.info("No screenshot provided.")

    if vision:
        with st.expander("Extracted screenshot text"):
            st.text(vision["extracted_text"] or "No text extracted.")

        with st.expander("Detected visual objects"):
            st.json(vision["detected_objects"])

    st.markdown("---")
    st.markdown("## Fusion Engine")

    signals = fusion["signals_used"]

    signal_df = pd.DataFrame([
        {
            "Module": item["source"],
            "Risk Score": item["score"],
            "Base Weight": item["base_weight"],
            "Effective Weight": item["effective_weight"]
        }
        for item in signals
    ])

    st.dataframe(
        signal_df,
        use_container_width=True,
        hide_index=True
    )

    # ======================================
    # QWEN3 AI ANALYST REPORT
    # ======================================

    st.markdown("---")
    st.markdown("## AI Analyst Report")

    llm = result.get("llm_explanation")

    if llm and llm.get("status") == "SUCCESS":

        st.caption(
            f"Generated locally using {llm.get('model', 'Qwen')}"
        )

        st.markdown(
            """
            <div class="p21-section">
                <div class="p21-status">
                    ● AI ANALYST REPORT GENERATED
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            llm.get("explanation", "No explanation generated.")
        )

    elif llm:

        st.warning(
            f"AI explanation unavailable: "
            f"{llm.get('error', 'Unknown error')}"
        )

    else:

        st.info("AI Analyst Report was not returned by the API.")

    with st.expander("Complete API response"):
        st.json(result)


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown('<div class="p21-brand">PROJECT 21</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="p21-subtitle">Security Intelligence Platform</div>',
        unsafe_allow_html=True
    )

    st.markdown('<div class="p21-line"></div>',
                unsafe_allow_html=True)

    page = st.radio(
        "NAVIGATION",
        ["Overview", "Threat Analysis", "Scan History"],
        label_visibility="visible"
    )

    st.markdown('<div class="p21-line"></div>',
                unsafe_allow_html=True)

    st.markdown("**SYSTEM STATUS**")

    st.markdown(
        '<div class="p21-status">● APPLICATION ACTIVE</div>',
        unsafe_allow_html=True
    )

    st.caption("API endpoint: 127.0.0.1:8000")
    st.caption("AI inference: Local environment")

    st.markdown('<div class="p21-line"></div>',
                unsafe_allow_html=True)

    st.caption("Project 21 · Multimodal Phishing Detection")
    st.caption("Academic prototype · Version 1.0")


# ---------------- OVERVIEW PAGE ----------------

if page == "Overview":

    st.markdown("# Security Operations Center")
    st.markdown(
        "Centralized monitoring and analysis of suspicious "
        "emails, URLs and website screenshots."
    )

    st.markdown('<div class="p21-line"></div>',
                unsafe_allow_html=True)

    history = st.session_state.history

    total = len(history)
    high = sum(1 for x in history if x["risk"] == "HIGH")
    medium = sum(1 for x in history if x["risk"] == "MEDIUM")
    low = sum(1 for x in history if x["risk"] == "LOW")

    a, b, c, d = st.columns(4)

    with a:
        card("Total scans", total, "Current session")
    with b:
        card("High risk", high, "Current session")
    with c:
        card("Medium risk", medium, "Current session")
    with d:
        card("Low risk", low, "Current session")

    st.markdown("")
    st.markdown("## Platform Modules")

    m1, m2 = st.columns(2)

    with m1:
        st.markdown("""
        <div class="p21-section">
        <h3>Email Intelligence</h3>
        <p>DistilBERT-based email classification and phishing probability analysis.</p>
        <span class="p21-status">● INTEGRATED</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="p21-section">
        <h3>Visual Intelligence</h3>
        <p>YOLO object detection and OCR-based screenshot text inspection.</p>
        <span class="p21-status">● INTEGRATED</span>
        </div>
        """, unsafe_allow_html=True)

    with m2:
        st.markdown("""
        <div class="p21-section">
        <h3>URL Intelligence</h3>
        <p>Heuristic URL analysis for suspicious patterns and domain indicators.</p>
        <span class="p21-status">● INTEGRATED</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="p21-section">
        <h3>Multimodal Fusion</h3>
        <p>Combines available analysis signals into a unified risk assessment.</p>
        <span class="p21-status">● INTEGRATED</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("## Recent Activity")

    if history:
        df = pd.DataFrame(history)
        st.dataframe(
            df[["time", "risk", "score", "inputs"]],
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No scans recorded in this session. Open Threat Analysis to begin.")


# ---------------- THREAT ANALYSIS PAGE ----------------

elif page == "Threat Analysis":

    st.markdown("# Threat Analysis")
    st.markdown(
        "Submit suspicious content for multimodal security analysis."
    )

    st.markdown('<div class="p21-line"></div>',
                unsafe_allow_html=True)

    with st.form("analysis_form"):

        st.markdown("### 01 — Email Information")

        subject = st.text_input(
            "Email subject",
            placeholder="Example: Urgent account verification required"
        )

        body = st.text_area(
            "Email body",
            placeholder="Paste the suspicious email content here...",
            height=140
        )

        st.markdown("### 02 — Website Information")

        url = st.text_input(
            "Website URL",
            placeholder="https://example.com/login"
        )

        st.markdown("### 03 — Visual Evidence")

        screenshot = st.file_uploader(
            "Upload website screenshot",
            type=["png", "jpg", "jpeg", "webp", "bmp"]
        )

        submitted = st.form_submit_button(
            "RUN SECURITY ANALYSIS",
            use_container_width=True
        )

    if submitted:

        if not subject.strip() and not body.strip() and not url.strip() and screenshot is None:
            st.warning("Provide at least one input before starting analysis.")

        else:
            data = {
                "subject": subject,
                "body": body,
                "url": url
            }

            files = None

            if screenshot:
                files = {
                    "screenshot": (
                        screenshot.name,
                        screenshot.getvalue(),
                        screenshot.type
                    )
                }

            try:
                with st.spinner(
                    "Processing inputs through the AI analysis pipeline..."
                ):
                    response = requests.post(
                        API_URL,
                        data=data,
                        files=files,
                        timeout=180
                    )

                if response.status_code == 200:

                    result = response.json()

                    st.session_state.latest_result = result

                    fusion = result["fusion_analysis"]

                    input_types = []
                    if subject.strip() or body.strip():
                        input_types.append("Email")
                    if url.strip():
                        input_types.append("URL")
                    if screenshot:
                        input_types.append("Screenshot")

                    record = {
                        "time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
                        "risk": fusion["risk_level"],
                        "score": fusion["final_risk_score"],
                        "inputs": ", ".join(input_types)
                    }

                    st.session_state.history.insert(0, record)

                    st.success("Analysis completed successfully.")

                    show_analysis(result)

                else:
                    st.error(f"API returned error {response.status_code}")
                    st.code(response.text)

            except requests.exceptions.ConnectionError:
                st.error(
                    "Cannot connect to FastAPI. "
                    "Make sure the backend is running."
                )

            except requests.exceptions.Timeout:
                st.error("Analysis timed out. Please try again.")

            except Exception as e:
                st.error(f"Unexpected error: {e}")


# ---------------- HISTORY PAGE ----------------

elif page == "Scan History":

    st.markdown("# Scan History")
    st.markdown(
        "Review analysis records created during the current application session."
    )

    st.markdown('<div class="p21-line"></div>',
                unsafe_allow_html=True)

    history = st.session_state.history

    if history:
        df = pd.DataFrame(history)

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download scan history CSV",
            data=csv,
            file_name="project21_scan_history.csv",
            mime="text/csv"
        )

        if st.button("Clear session history"):
            st.session_state.history = []
            st.rerun()

    else:
        st.info("No scan history available yet.")
