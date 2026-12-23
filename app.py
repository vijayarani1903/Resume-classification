
import streamlit as st
import pandas as pd
import joblib
import re
import os
import html
from datetime import datetime

from pypdf import PdfReader
from docx import Document


# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="ResumeAI | Smart Classification",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM STYLING
# =========================================================
st.markdown("""
<style>
.stApp {
    background: #0b1120;
    color: #e5e7eb;
}
[data-testid="stHeader"] {
    background: rgba(11, 17, 32, 0.95);
}
[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #273449;
}
[data-testid="stSidebar"] * {
    color: #e5e7eb;
}
.main-title {
    color: #ffffff;
    font-size: clamp(28px, 4vw, 40px);
    font-weight: 800;
    letter-spacing: -1px;
    margin-bottom: 4px;
}
.subtitle {
    color: #9ca3af;
    font-size: 15px;
    margin-bottom: 24px;
}
.section-title {
    color: #c4b5fd;
    font-size: 21px;
    font-weight: 750;
    margin: 8px 0 14px 0;
}
.hero {
    background: linear-gradient(120deg, #172554 0%, #312e81 55%, #4c1d95 100%);
    border: 1px solid #6366f1;
    border-radius: 18px;
    padding: 25px;
    margin: 8px 0 22px 0;
}
.hero-title {
    color: white;
    font-size: 25px;
    font-weight: 800;
    margin-bottom: 5px;
}
.hero-copy {
    color: #ddd6fe;
    font-size: 14px;
}
.result-card {
    background: linear-gradient(135deg, #172554, #312e81);
    border: 1px solid #818cf8;
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    margin: 14px 0;
}
.result-label {
    color: #c4b5fd;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.4px;
}
.result-value {
    color: #ffffff;
    font-size: 30px;
    font-weight: 850;
    margin-top: 8px;
}
.skill-chip {
    display: inline-block;
    background: #25245a;
    border: 1px solid #7c3aed;
    color: #ddd6fe;
    border-radius: 20px;
    padding: 6px 11px;
    margin: 4px 5px 4px 0;
    font-size: 13px;
}
.info-card {
    background: #151f32;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 16px;
    min-height: 110px;
}
.info-label {
    color: #9ca3af;
    font-size: 12px;
}
.info-value {
    color: #ffffff;
    font-size: 23px;
    font-weight: 800;
    margin-top: 7px;
}
div[data-testid="stMetric"] {
    background: #151f32;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 14px;
}
div.stButton > button, div.stDownloadButton > button {
    background: linear-gradient(90deg, #6366f1, #8b5cf6);
    color: white;
    border: 0;
    border-radius: 10px;
    font-weight: 700;
    min-height: 42px;
}
div.stButton > button:hover, div.stDownloadButton > button:hover {
    background: linear-gradient(90deg, #4f46e5, #7c3aed);
    color: white;
    border: 0;
}
.footer {
    color: #64748b;
    text-align: center;
    padding: 24px 0 8px 0;
    font-size: 12px;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# MODEL LOADING
# =========================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    BASE_DIR,
    "final_resume_classification_model.pkl"
)


@st.cache_resource
def load_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            "Model file not found. Keep "
            "final_resume_classification_model.pkl "
            "in the same folder as app.py."
        )

    return joblib.load(model_path)


try:
    model = load_model(MODEL_PATH)

except Exception as exc:
    st.error(f"Could not load the trained model: {exc}")
    st.info(
        "Check that the model file is present and that your local "
        "scikit-learn version matches the version used to train it. "
        "Your training environment used scikit-learn 1.6.1."
    )
    st.stop()


# =========================================================
# SESSION STATE
# =========================================================
if "history" not in st.session_state:
    st.session_state.history = []

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None


# =========================================================
# HISTORY NORMALIZATION
# Fixes KeyError caused by inconsistent history keys.
# =========================================================
def normalize_history_record(item):

    if not isinstance(item, dict):
        return None

    filename = (
        item.get("File")
        or item.get("file_name")
        or item.get("filename")
        or "Unknown"
    )

    category = (
        item.get("Predicted category")
        or item.get("category")
        or item.get("predicted_category")
        or item.get("prediction")
        or "Unknown"
    )

    words = item.get(
        "Words",
        item.get("word_count", item.get("words", 0))
    )

    skills = item.get(
        "Detected skills",
        item.get("detected_skills", 0)
    )

    timestamp = (
        item.get("Analyzed at")
        or item.get("timestamp")
        or item.get("date")
        or "Unknown"
    )

    return {
        "File": filename,
        "Predicted category": category,
        "Words": words,
        "Detected skills": skills,
        "Analyzed at": timestamp
    }


def get_history_dataframe():

    records = []

    for item in st.session_state.history:
        normalized = normalize_history_record(item)

        if normalized is not None:
            records.append(normalized)

    return pd.DataFrame(
        records,
        columns=[
            "File",
            "Predicted category",
            "Words",
            "Detected skills",
            "Analyzed at"
        ]
    )


# =========================================================
# TEXT CLEANING AND EXTRACTION
# =========================================================
def clean_text(text):

    text = str(text).lower()
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


def extract_resume_text(uploaded_file):

    extension = os.path.splitext(
        uploaded_file.name
    )[1].lower()

    if extension == ".pdf":

        reader = PdfReader(uploaded_file)

        text = "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    elif extension == ".docx":

        document = Document(uploaded_file)

        text = "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
        )

    else:
        raise ValueError(
            "Only PDF and DOCX files are supported."
        )

    return text


# =========================================================
# SKILLS EXTRACTION
# Keyword-based supporting analysis.
# =========================================================
SKILL_KEYWORDS = [
    "python", "java", "javascript", "typescript",
    "c++", "c#", "sql", "html", "css", "react",
    "angular", "node.js", "django", "flask",
    "machine learning", "deep learning", "nlp",
    "data analysis", "pandas", "numpy",
    "scikit-learn", "tensorflow", "pytorch",
    "power bi", "tableau", "excel", "git",
    "github", "aws", "azure", "docker",
    "kubernetes", "linux", "agile", "scrum",
    "workday", "peoplesoft", "oracle", "hcm",
    "hris", "sap", "integration", "payroll",
    "recruitment"
]


def extract_skills(cleaned_text):

    found = []

    padded_text = f" {cleaned_text} "

    for skill in SKILL_KEYWORDS:

        pattern = re.escape(skill.lower())

        if re.search(
            r"(?<![a-z0-9])" + pattern + r"(?![a-z0-9])",
            padded_text
        ):
            found.append(skill)

    return sorted(set(found))


# =========================================================
# CLASSIFICATION
# =========================================================
def classify_resume(uploaded_file):

    raw_text = extract_resume_text(uploaded_file)

    if not raw_text.strip():
        raise ValueError(
            "No readable text was found. If this is a scanned PDF, "
            "OCR may be required."
        )

    cleaned = clean_text(raw_text)

    if not cleaned:
        raise ValueError(
            "No usable text remained after text cleaning."
        )

    words = cleaned.split()

    # These feature calculations must match the training dataset.
    resume_data = pd.DataFrame({
        "cleaned_text": [cleaned],
        "cleaned_word_count": [len(words)],
        "cleaned_character_count": [len(cleaned)],
        "unique_word_count": [len(set(words))]
    })

    predicted_category = model.predict(resume_data)[0]

    # Raw SVM decision scores (not probabilities).
    decision_scores = None

    if hasattr(model, "decision_function"):

        try:
            raw_scores = model.decision_function(resume_data)

            if (
                getattr(raw_scores, "ndim", 1) == 2
                and raw_scores.shape[1] == len(model.classes_)
            ):

                decision_scores = pd.DataFrame({
                    "Category": model.classes_,
                    "Decision score": raw_scores[0]
                }).sort_values(
                    "Decision score",
                    ascending=False
                )

        except Exception:
            decision_scores = None

    skills = extract_skills(cleaned)

    return {
        "file_name": uploaded_file.name,
        "category": str(predicted_category),
        "raw_text": raw_text,
        "cleaned_text": cleaned,
        "word_count": len(words),
        "character_count": len(cleaned),
        "unique_word_count": len(set(words)),
        "skills": skills,
        "decision_scores": decision_scores,
        "timestamp": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )
    }


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
with st.sidebar:

    st.markdown("## 📄 ResumeAI")
    st.caption("INTELLIGENT RESUME CLASSIFICATION")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Resume Analyzer",
            "Analytics",
            "Prediction History",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### 🧠 Model details")
    st.write("**Algorithm:** Linear SVM")
    st.write("**Text features:** TF-IDF")
    st.write("**Input formats:** PDF and DOCX")
    st.write("**Categories:** 4")

    st.divider()

    st.caption("ResumeAI")


# =========================================================
# DASHBOARD
# =========================================================
if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Welcome to ResumeAI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'A smart workspace for machine-learning-based resume classification.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="hero">
        <div class="hero-title">
            Turn resumes into structured insights.
        </div>
        <div class="hero-copy">
            Upload a PDF or DOCX resume, analyze its content, and predict
            the most relevant category using your trained Linear SVM model.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # FIX: Always normalize history before reading category fields.
    history_df = get_history_dataframe()

    total = len(history_df)

    if not history_df.empty:
        category_counts = (
            history_df["Predicted category"]
            .fillna("Unknown")
            .value_counts()
        )
    else:
        category_counts = pd.Series(dtype="int64")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Resumes analyzed this session",
        total
    )

    c2.metric(
        "Job categories",
        4
    )

    c3.metric(
        "ML algorithm",
        "Linear SVM"
    )

    st.markdown(
        '<div class="section-title">Explore the application</div>',
        unsafe_allow_html=True
    )

    a, b = st.columns(2)

    with a:
        st.markdown("#### 📤 Resume Analyzer")
        st.write(
            "Upload a resume, predict its category, inspect "
            "extracted skills, and review document statistics."
        )

    with b:
        st.markdown("#### 📊 Analytics")
        st.write(
            "Review category counts and recent predictions "
            "from the current session."
        )

    if total:

        st.markdown("#### Recent category distribution")
        st.bar_chart(category_counts)

        st.markdown("#### Recent predictions")
        st.dataframe(
            history_df.tail(5).iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info(
            "No resumes have been analyzed in this session yet. "
            "Open Resume Analyzer to get started."
        )


# =========================================================
# RESUME ANALYZER
# =========================================================
elif page == "Resume Analyzer":

    st.markdown(
        '<div class="main-title">Resume Analyzer</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Upload a resume to identify its predicted professional category.'
        '</div>',
        unsafe_allow_html=True
    )

    upload_col, guide_col = st.columns([1.35, 1])

    with upload_col:

        st.markdown(
            '<div class="section-title">📤 Upload your resume</div>',
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader(
            "Choose a PDF or DOCX file",
            type=["pdf", "docx"],
            help="For best results, use a text-based PDF or a DOCX document."
        )

        if uploaded_file:

            st.success(
                f"Ready to analyze: {uploaded_file.name}"
            )

            st.caption(
                f"File size: {uploaded_file.size / 1024:.1f} KB"
            )

        analyze_clicked = st.button(
            "✨ Analyze Resume",
            type="primary",
            use_container_width=True,
            disabled=uploaded_file is None
        )

    with guide_col:

        st.markdown(
            '<div class="section-title">How it works</div>',
            unsafe_allow_html=True
        )

        st.markdown("""
        **01 · Upload**

        Select a PDF or DOCX resume.

        **02 · Extract**

        Text is extracted and cleaned.

        **03 · Classify**

        The trained model predicts one of four categories.

        **04 · Review**

        Explore the prediction, detected keywords, and document statistics.
        """)

    if analyze_clicked and uploaded_file is not None:

        try:

            with st.spinner("Analyzing resume content..."):

                result = classify_resume(uploaded_file)

                st.session_state.latest_result = result

                # Consistent history structure.
                history_record = {
                    "File": result["file_name"],
                    "Predicted category": result["category"],
                    "Words": result["word_count"],
                    "Detected skills": len(result["skills"]),
                    "Analyzed at": result["timestamp"]
                }

                st.session_state.history.append(
                    history_record
                )

            st.success("Resume analysis completed.")

        except Exception as exc:

            st.error(
                f"Could not analyze this resume: {exc}"
            )

    result = st.session_state.latest_result

    if result:

        st.divider()

        st.markdown(
            '<div class="section-title">🎯 Classification result</div>',
            unsafe_allow_html=True
        )

        safe_category = html.escape(
            result["category"]
        )

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">
                    PREDICTED RESUME CATEGORY
                </div>
                <div class="result-value">
                    {safe_category}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        m1, m2, m3 = st.columns(3)

        m1.metric(
            "Word count",
            f'{result["word_count"]:,}'
        )

        m2.metric(
            "Character count",
            f'{result["character_count"]:,}'
        )

        m3.metric(
            "Unique words",
            f'{result["unique_word_count"]:,}'
        )

        st.markdown("#### 🧩 Detected skills and keywords")

        if result["skills"]:

            chips = "".join(
                f'<span class="skill-chip">'
                f'{html.escape(skill)}'
                f'</span>'
                for skill in result["skills"]
            )

            st.markdown(
                chips,
                unsafe_allow_html=True
            )

        else:

            st.info(
                "No terms from the current keyword list were detected."
            )

        if result["decision_scores"] is not None:

            st.markdown("#### Model decision scores")

            st.bar_chart(
                result["decision_scores"].set_index(
                    "Category"
                )["Decision score"]
            )

            st.caption(
                "These are raw SVM decision scores, not probabilities "
                "or calibrated confidence percentages."
            )

        with st.expander("🔍 View extracted resume text"):

            st.text(result["raw_text"])

        report = pd.DataFrame([{
            "File": result["file_name"],
            "Predicted category": result["category"],
            "Word count": result["word_count"],
            "Character count": result["character_count"],
            "Unique words": result["unique_word_count"],
            "Detected skills": ", ".join(result["skills"]),
            "Analyzed at": result["timestamp"]
        }])

        st.download_button(
            "⬇️ Download this result as CSV",
            data=report.to_csv(index=False).encode("utf-8"),
            file_name="resume_classification_report.csv",
            mime="text/csv",
            use_container_width=True
        )


# =========================================================
# ANALYTICS
# =========================================================
elif page == "Analytics":

    st.markdown(
        '<div class="main-title">Analytics</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'A summary of resumes analyzed during this application session.'
        '</div>',
        unsafe_allow_html=True
    )

    # FIX: Use normalized history instead of assuming a specific key.
    history_df = get_history_dataframe()

    if history_df.empty:

        st.info(
            "No analysis data yet. Analyze a resume to populate this page."
        )

    else:

        counts = (
            history_df["Predicted category"]
            .fillna("Unknown")
            .value_counts()
        )

        x1, x2 = st.columns(2)

        x1.metric(
            "Total resumes analyzed",
            len(history_df)
        )

        x2.metric(
            "Categories represented",
            history_df["Predicted category"].nunique()
        )

        st.markdown("#### Predicted category distribution")

        st.bar_chart(counts)

        st.markdown("#### Analysis records")

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Download all session results",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="resume_analysis_history.csv",
            mime="text/csv"
        )

        st.caption(
            "Analytics are based only on resumes analyzed in the current session."
        )


# =========================================================
# PREDICTION HISTORY
# =========================================================
elif page == "Prediction History":

    st.markdown(
        '<div class="main-title">Prediction History</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Review the resumes analyzed during this browser session.'
        '</div>',
        unsafe_allow_html=True
    )

    # FIX: Normalize records before displaying or exporting.
    history_df = get_history_dataframe()

    if history_df.empty:

        st.info(
            "Your prediction history is empty. "
            "Analyze a resume to see records here."
        )

    else:

        st.dataframe(
            history_df.iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "⬇️ Export prediction history",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear session history"):

            st.session_state.history = []
            st.session_state.latest_result = None

            st.rerun()


# =========================================================
# ABOUT PROJECT
# =========================================================
elif page == "About Project":

    st.markdown(
        '<div class="main-title">About ResumeAI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Project overview, model information, and supported categories.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Project overview")

    st.write(
        "ResumeAI is a machine-learning application that extracts text from "
        "PDF and DOCX resumes, applies the project's text-cleaning process, "
        "and predicts a resume category using a trained classification pipeline."
    )

    st.markdown("### Model pipeline")

    st.markdown("""
    1. Resume text extraction
    2. Text normalization and cleaning
    3. TF-IDF text feature extraction
    4. Numeric feature scaling
    5. Linear Support Vector Machine classification
    """)

    st.markdown("### Supported categories")

    categories = [
        "Workday",
        "React Developer",
        "PeopleSoft",
        "SQL Developer"
    ]

    cols = st.columns(4)

    for col, category in zip(cols, categories):
        col.markdown(f"**{category}**")

    st.warning(
        "This application provides a predicted category, not a hiring "
        "decision or a guarantee that a candidate is qualified for a role."
    )

    st.info(
        "The skills section uses keyword matching. It is not a separately "
        "trained machine-learning model."
    )


# =========================================================
# FOOTER
# =========================================================
st.markdown("---")

st.markdown(
    '<div class="footer">'
    'Built with Python, Streamlit and Machine Learning'
    '<br>ResumeAI | Intelligent Resume Classification System'
    '</div>',
    unsafe_allow_html=True
)
