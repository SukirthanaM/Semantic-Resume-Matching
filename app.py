import re
import html
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import spacy
import fitz
from docx import Document

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="NEXUS AI | Resume Intelligence",
    page_icon="✨",
    layout="wide"
)


# =========================================================
# CUSTOM STYLING
# =========================================================


st.markdown("""
<style>

/* Main application background */
.stApp {
    background: linear-gradient(120deg, #080b18 0%, #11102b 55%, #1a1040 100%);
    color: #f5f3ff !important;
}

/* General text */
.stApp p,
.stApp li {
    color: #f5f3ff;
}

/* Keep headings visible */
h1, h2, h3, h4, h5, h6 {
    color: #f7f4ff !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #100d2c, #211044);
}

/* Headings */
h1, h2, h3, h4, h5, h6 {
    color: #f7f4ff !important;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: #1b1938;
    border: 1px solid #51417e;
    border-radius: 16px;
    padding: 18px;
}

div[data-testid="stMetricValue"],
div[data-testid="stMetricLabel"] {
    color: #ffffff !important;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, #9639e8, #168bdc);
    color: #ffffff !important;
    border: 0;
    border-radius: 10px;
    font-weight: 700;
    min-height: 44px;
}

/* Input fields */
.stTextInput input,
.stTextArea textarea,
.stNumberInput input {
    color: #ffffff !important;
    background-color: #211d40 !important;
}

/* Select boxes */
.stSelectbox div[data-baseweb="select"] {
    color: #ffffff !important;
}

/* Dataframes */
div[data-testid="stDataFrame"] {
    border: 1px solid #51417e;
    border-radius: 10px;
}

/* Markdown text */
.stMarkdown {
    color: #f5f3ff !important;
}
/* Fix text visibility inside light-colored cards */
div[data-testid="stVerticalBlockBorderWrapper"] p,
div[data-testid="stVerticalBlockBorderWrapper"] span,
div[data-testid="stVerticalBlockBorderWrapper"] label {
    color: #25213d !important;
}

/* Fix graph text */
.stPlotlyChart text {
    fill: #f5f3ff !important;
}

/* Fix text visibility inside Streamlit info boxes */
div[data-testid="stAlert"] {
    background-color: #edf2ff !important;
}

div[data-testid="stAlert"] * {
    color: #25213d !important;
}

/* Download buttons - all workspace pages */
div[data-testid="stDownloadButton"] button {
    background: linear-gradient(90deg, #9639e8, #168bdc) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
}

/* Ensure download button text and icons are visible */
div[data-testid="stDownloadButton"] button p,
div[data-testid="stDownloadButton"] button span {
    color: #ffffff !important;
}

</style>
""", unsafe_allow_html=True)



# =========================================================
# MODEL LOADING
# =========================================================

@st.cache_resource(show_spinner="Loading SBERT model...")
def load_sbert():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


@st.cache_resource(show_spinner="Loading spaCy word embedding model...")
def load_spacy():
    return spacy.load("en_core_web_md")


# =========================================================
# DOCUMENT EXTRACTION
# =========================================================

def extract_resume_text(uploaded_file):
    """Extract text from PDF, DOCX or TXT uploaded by the user."""
    name = uploaded_file.name.lower()
    data = uploaded_file.getvalue()

    if name.endswith(".pdf"):
        text_parts = []
        with fitz.open(stream=data, filetype="pdf") as pdf:
            for page in pdf:
                text_parts.append(page.get_text("text"))
        return "\n".join(text_parts)

    if name.endswith(".docx"):
        document = Document(BytesIO(data))
        parts = [p.text for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        parts.append(cell.text)
        return "\n".join(parts)

    if name.endswith(".txt"):
        return data.decode("utf-8", errors="ignore")

    raise ValueError("Unsupported file format. Upload PDF, DOCX or TXT.")


# =========================================================
# TEXT PREPROCESSING
# =========================================================

def clean_text(text):
    if text is None:
        return ""
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = text.lower()
    # Keep technical characters such as C++, C#, .NET and scikit-learn.
    text = re.sub(r"[^a-z0-9+#./\-\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# =========================================================
# RESUME SECTION DETECTION
# =========================================================

SECTION_HEADINGS = {
    "Summary": ["professional summary", "career objective", "summary", "objective", "profile"],
    "Skills": ["technical skills", "key skills", "core competencies", "skills", "skill set"],
    "Experience": ["professional experience", "work experience", "employment history", "work history", "experience"],
    "Education": ["academic background", "educational qualifications", "education"],
    "Projects": ["academic projects", "personal projects", "projects"],
    "Certifications": ["certifications", "certificates", "licenses"],
    "Internships": ["internship experience", "internships", "internship"],
    "Achievements": ["key achievements", "accomplishments", "highlights", "achievements"]
}


def split_resume_sections(resume_text, nlp):
    """Split resume into sentence records while retaining detected section."""
    records = []
    current_section = "Header"

    for raw_line in resume_text.splitlines():
        line = raw_line.replace("\t", " ").strip()
        if not line:
            continue

        normalized = re.sub(r"[^a-z ]", "", line.lower()).strip()
        heading_found = None

        for section, headings in SECTION_HEADINGS.items():
            if normalized in headings:
                heading_found = section
                break

        if heading_found:
            current_section = heading_found
            continue

        # Also handle headings followed by content on the same line.
        content = line
        for section, headings in SECTION_HEADINGS.items():
            for heading in headings:
                pattern = re.compile(r"^\s*" + re.escape(heading) + r"\s*[:\-|]?\s*", re.I)
                match = pattern.match(content)
                if match:
                    current_section = section
                    content = content[match.end():].strip()
                    break

        if not content:
            continue

        doc = nlp(content)
        for sentence in doc.sents:
            sentence_text = sentence.text.strip()
            if len(sentence_text.split()) >= 3:
                records.append({
                    "sentence": sentence_text,
                    "section": current_section
                })

    return records


# =========================================================
# REQUIREMENT EXTRACTION
# =========================================================

COMMON_SKILLS = [
    "python", "java", "c++", "c#", "sql", "mysql", "postgresql", "mongodb",
    "machine learning", "deep learning", "artificial intelligence", "data science",
    "data analysis", "data analytics", "pandas", "numpy", "scikit-learn",
    "tensorflow", "pytorch", "power bi", "tableau", "excel", "aws", "azure",
    "google cloud", "cloud computing", "docker", "kubernetes", "git", "github",
    "html", "css", "javascript", "react", "django", "flask", "communication",
    "leadership", "problem solving", "project management", "teamwork",
    "recruitment", "talent acquisition", "employee relations",
    "performance management", "compensation and benefits",
    "employment laws", "payroll", "training and development",
    " human resource management", " hr policies", "customer service",
    "financial analysis", "accounting", "networking", "cybersecurity"
]


def extract_requirements(job_description):
    """Extract requirements from bullet lines and known skill phrases."""
    requirements = []

    for line in job_description.splitlines():
        line = line.strip(" \t-*•▪◦1234567890.)")
        if len(line.split()) >= 2 and len(line) < 140:
            if re.search(
                r"\b(require|responsibilit|qualification|skill|experience|knowledge|proficien|degree|ability|must|should|familiar)\b",
                line, re.I
            ):
                requirements.append(line.strip())

    lower_jd = job_description.lower()
    for skill in COMMON_SKILLS:
        skill = skill.strip()
        if skill and re.search(r"(?<!\w)" + re.escape(skill) + r"(?!\w)", lower_jd):
            requirements.append(skill)

    # If no structured/bullet requirements were found, use JD sentences.
    if not requirements:
        try:
            nlp = load_spacy()
            requirements = [
                s.text.strip() for s in nlp(job_description).sents
                if len(s.text.split()) >= 3
            ]
        except Exception:
            requirements = [
                part.strip() for part in re.split(r"[.\n;]", job_description)
                if len(part.split()) >= 3
            ]

    # Remove duplicates, preserving order.
    unique = []
    seen = set()
    for item in requirements:
        item = re.sub(r"\s+", " ", item).strip(" .:-")
        key = item.lower()
        if item and key not in seen:
            seen.add(key)
            unique.append(item)

    return unique[:60]


# =========================================================
# MODEL COMPARISON
# =========================================================

def calculate_tfidf(resume_text, job_text):
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=10000
    )
    matrix = vectorizer.fit_transform([resume_text, job_text])
    return float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0] * 100)


def calculate_word_embedding(resume_text, job_text, nlp):
    def get_vector(text):
        doc = nlp(str(text))
        vectors = [
            token.vector for token in doc
            if token.has_vector and not token.is_space and not token.is_punct
        ]
        if not vectors:
            return np.zeros(nlp.vocab.vectors_length)
        return np.mean(vectors, axis=0)

    resume_vector = get_vector(resume_text).reshape(1, -1)
    job_vector = get_vector(job_text).reshape(1, -1)
    return float(cosine_similarity(resume_vector, job_vector)[0][0] * 100)


def calculate_sbert(resume_text, job_text, model):
    vectors = model.encode(
        [resume_text, job_text],
        convert_to_numpy=True,
        show_progress_bar=False
    )
    return float(cosine_similarity(vectors[0:1], vectors[1:2])[0][0] * 100)


# =========================================================
# REQUIREMENT-LEVEL EVIDENCE ANALYSIS
# =========================================================

def analyze_requirements(requirements, resume_records, model):
    eligible = [r for r in resume_records if r["section"] != "Header"]

    if not eligible:
        eligible = resume_records

    if not eligible:
        return pd.DataFrame(columns=[
            "Requirement", "Similarity", "Adjusted Similarity",
            "Classification", "Supporting Evidence", "Source Section"
        ])

    sentences = [r["sentence"] for r in eligible]
    sentence_embeddings = model.encode(
        sentences,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    results = []

    for requirement in requirements:
        req_embedding = model.encode(
            [requirement],
            convert_to_numpy=True,
            show_progress_bar=False
        )
        scores = cosine_similarity(req_embedding, sentence_embeddings).flatten()
        best_index = int(np.argmax(scores))
        best_score = float(scores[best_index])

        evidence = sentences[best_index]
        section = eligible[best_index]["section"]

        # Small section adjustment as specified in the research method.
        adjusted = min(1.0, best_score + 0.03) if section in [
            "Projects", "Experience", "Work Experience", "Internships"
        ] else best_score

        if adjusted >= 0.75:
            status = "Strongly Matched"
        elif adjusted >= 0.60:
            status = "Moderately Matched"
        elif adjusted >= 0.45:
            status = "Weakly Matched"
        else:
            status = "Missing"
            evidence = "No sufficiently similar evidence found"
            section = "Not Found"

        results.append({
            "Requirement": requirement,
            "Similarity": round(best_score * 100, 2),
            "Adjusted Similarity": round(adjusted * 100, 2),
            "Classification": status,
            "Supporting Evidence": evidence,
            "Source Section": section
        })

    return pd.DataFrame(results)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("<h1 style='text-align:center;'>✦ NEXUS AI</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;letter-spacing:4px;font-size:11px;'>RESUME INTELLIGENCE</p>", unsafe_allow_html=True)
    st.divider()
    page = st.radio(
        "WORKSPACE",
        [
            "🏠 Dashboard",
            "📄 Resume Analysis",
            "🎯 Requirement Analysis",
            "⚖️ Model Comparison",
            "📊 Overall Insights",
            "ℹ️ Research Overview"
        ],
        label_visibility="visible"
    )
    st.divider()
    st.caption("✦ AI ENGINE")
    st.caption("SBERT · TF-IDF · Word Embeddings")
    st.info("🧪 Research Prototype\n\nTransformer-based semantic matching")


# =========================================================
# SESSION STATE
# =========================================================

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None


# =========================================================
# DASHBOARD
# =========================================================

if page == "🏠 Dashboard":
    st.title("✨ NEXUS AI")
    st.subheader("Enhancing Resume–Job Description Matching")
    st.write(
        "Transformer-based semantic similarity using SBERT, compared with "
        "TF-IDF and Static Word Embeddings. Explore candidate–job alignment "
        "through document-level matching and requirement-level evidence."
    )
    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.metric("Matching Methods", "3")
    c2.metric("Evidence Categories", "4")
    c3.metric("Analysis Type", "Semantic")
    st.markdown("### Welcome to your workspace")
    a, b, c = st.columns(3)
    a.info("📄 **Resume Intelligence**\n\nUpload and process candidate resumes.")
    b.info("🎯 **Evidence-Based Matching**\n\nIdentify supported and missing requirements.")
    c.info("⚖️ **Model Evaluation**\n\nCompare TF-IDF, Word Embeddings and SBERT.")


# =========================================================
# RESUME ANALYSIS
# =========================================================

elif page == "📄 Resume Analysis":
    st.title("📄 Resume Intelligence")
    st.caption(
        "Upload one resume and compare it against one or more job descriptions. "
        "Separate multiple job descriptions with a line containing ---."
    )

    left, right = st.columns(2)

    with left:
        st.markdown("### 📑 Resume Document Processing")
        uploaded_resume = st.file_uploader(
            "Upload candidate resume",
            type=["pdf", "docx", "txt"],
            key="resume_upload"
        )

    with right:
        st.markdown("### 💼 Job Description(s)")
        job_descriptions_input = st.text_area(
            "Enter one or more job descriptions",
            height=230,
            placeholder=(
                "Job Title: Instrumentation Project Engineer\n"
                "Paste the first complete job description here...\n\n"
                "---\n\n"
                "Job Title: Procurement Engineer\n"
                "Paste the second complete job description here..."
            )
        )

    st.caption(
        "For multiple jobs, place --- on its own line between job descriptions. "
        "For a single job, just paste the description normally."
    )

    if st.button("🚀 START ANALYSIS", use_container_width=True):
        if uploaded_resume is None:
            st.error("Please upload a resume first.")
        elif not job_descriptions_input.strip():
            st.error("Please enter at least one job description.")
        else:
            try:
                with st.spinner(
                    "Extracting the resume and comparing it with the job descriptions..."
                ):
                    raw_resume = extract_resume_text(uploaded_resume)
                    cleaned_resume = clean_text(raw_resume)

                    if len(cleaned_resume.split()) < 10:
                        raise ValueError(
                            "Very little text was extracted. If this is a scanned PDF, "
                            "please use a text-based PDF or upload a DOCX/TXT file."
                        )

                    # Split descriptions on a standalone line containing ---.
                    job_texts = [
                        item.strip()
                        for item in re.split(
                            r"(?m)^\s*---{1,}\s*$",
                            job_descriptions_input
                        )
                        if item.strip()
                    ]

                    if not job_texts:
                        raise ValueError("No usable job descriptions were found.")

                    sbert = load_sbert()
                    nlp = load_spacy()
                    resume_records = split_resume_sections(raw_resume, nlp)

                    job_results = []

                    for index, job_text in enumerate(job_texts, start=1):
                        cleaned_job = clean_text(job_text)

                        # Use the first non-empty line as a readable job label.
                        job_title = next(
                            (
                                line.strip().lstrip("#-*• ").strip()
                                for line in job_text.splitlines()
                                if line.strip()
                            ),
                            f"Job Description {index}"
                        )
                        if len(job_title) > 85:
                            job_title = f"Job Description {index}"

                        tfidf_score = calculate_tfidf(
                            cleaned_resume, cleaned_job
                        )
                        word_score = calculate_word_embedding(
                            cleaned_resume, cleaned_job, nlp
                        )
                        sbert_score = calculate_sbert(
                            cleaned_resume, cleaned_job, sbert
                        )

                        requirements = extract_requirements(job_text)
                        evidence_df = analyze_requirements(
                            requirements, resume_records, sbert
                        )

                        job_results.append({
                            "job_number": index,
                            "job_title": job_title,
                            "job_description": job_text,
                            "tfidf_score": tfidf_score,
                            "word_score": word_score,
                            "sbert_score": sbert_score,
                            "evidence_df": evidence_df,
                            "requirements": requirements
                        })

                    comparison_df = pd.DataFrame([
                        {
                            "Job Number": item["job_number"],
                            "Job Description": item["job_title"],
                            "TF-IDF (%)": round(item["tfidf_score"], 2),
                            "Word Embeddings (%)": round(item["word_score"], 2),
                            "SBERT (%)": round(item["sbert_score"], 2)
                        }
                        for item in job_results
                    ])

                    # Rank jobs independently by each model.
                    for score_col, rank_col in [
                        ("TF-IDF (%)", "TF-IDF Rank"),
                        ("Word Embeddings (%)", "Word Embeddings Rank"),
                        ("SBERT (%)", "SBERT Rank")
                    ]:
                        comparison_df[rank_col] = (
                            comparison_df[score_col]
                            .rank(ascending=False, method="min")
                            .astype(int)
                        )

                    # SBERT is used as the default semantic ranking display.
                    comparison_df = comparison_df.sort_values(
                        "SBERT Rank"
                    ).reset_index(drop=True)

                    first = job_results[0]
                    result = {
                        "filename": uploaded_resume.name,
                        "resume_text": raw_resume,
                        "job_description": first["job_description"],
                        "tfidf_score": first["tfidf_score"],
                        "word_score": first["word_score"],
                        "sbert_score": first["sbert_score"],
                        "evidence_df": first["evidence_df"],
                        "requirements": first["requirements"],
                        "job_results": job_results,
                        "comparison_df": comparison_df
                    }

                    st.session_state.analysis_result = result

                st.success(
                    f"Analysis completed! Compared 1 resume against "
                    f"{len(job_results)} job description(s)."
                )

            except Exception as error:
                st.error(f"Analysis could not be completed: {error}")

    result = st.session_state.analysis_result

    if result:
        st.divider()
        st.markdown("### 🏆 Job Description Ranking")
        st.caption(
            "Jobs are displayed in SBERT rank order. Similarity scores are "
            "model outputs, not probabilities of getting hired."
        )

        comparison_df = result.get("comparison_df")

        if comparison_df is not None and not comparison_df.empty:
            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True
            )

            chart_df = comparison_df.sort_values("SBERT (%)", ascending=True)

            fig = px.bar(
                chart_df,
                x="SBERT (%)",
                y="Job Description",
                orientation="h",
                text="SBERT (%)",
                title="Job Description Ranking by SBERT Similarity",
                color="SBERT (%)",
                color_continuous_scale=["#673ab7", "#a45be8", "#35c9ff"]
            )
            fig.update_traces(
                texttemplate="%{x:.2f}%",
                textposition="outside",
                cliponaxis=False
            )
            fig.update_layout(
                height=max(350, 75 * len(chart_df)),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#eeeaff",
                coloraxis_showscale=False,
                xaxis_title="SBERT Similarity (%)",
                yaxis_title="Job Description",
                margin=dict(l=10, r=65, t=55, b=20)
            )
            
            # Improve graph text visibility
            fig.update_xaxes(
                title_font_color="#ffffff",
                tickfont_color="#ffffff"
            )

            fig.update_yaxes(
                title_font_color="#ffffff",
                tickfont_color="#ffffff"
            )

            fig.update_layout(
                legend_font_color="#ffffff"
            )

            fig.update_traces(
                textfont_color="#ffffff"
            )


            st.plotly_chart(fig, use_container_width=True)

            st.download_button(
                "⬇️ Download Multi-Job Comparison (CSV)",
                comparison_df.to_csv(index=False).encode("utf-8"),
                file_name="nexus_multi_job_comparison.csv",
                mime="text/csv"
            )

            st.markdown("### 🔎 Requirement-Level Evidence")
            job_options = {
                f"{item['job_number']}. {item['job_title']}": item
                for item in result["job_results"]
            }
            selected_job_label = st.selectbox(
                "Choose a job description to inspect its requirements",
                list(job_options.keys())
            )
            selected_job = job_options[selected_job_label]
            evidence_df = selected_job["evidence_df"]

            if not evidence_df.empty:
                counts = evidence_df["Classification"].value_counts()
                metric_cols = st.columns(4)
                for col, label in zip(
                    metric_cols,
                    [
                        "Strongly Matched",
                        "Moderately Matched",
                        "Weakly Matched",
                        "Missing"
                    ]
                ):
                    col.metric(label, int(counts.get(label, 0)))

                st.dataframe(
                    evidence_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.download_button(
                    "⬇️ Download Selected Job Evidence (CSV)",
                    evidence_df.to_csv(index=False).encode("utf-8"),
                    file_name="nexus_requirement_analysis.csv",
                    mime="text/csv",
                    key="download_selected_evidence"
                )
            else:
                st.info(
                    "No requirements were extracted from this job description."
                )
        else:
            st.warning("No job comparison results are available.")


# =========================================================
# REQUIREMENT ANALYSIS PAGE
# =========================================================

elif page == "🎯 Requirement Analysis":
    st.title("🎯 Requirement Analysis")
    result = st.session_state.analysis_result
    if result is None:
        st.info("Run an analysis from the Resume Analysis page first.")
    else:
        df = result["evidence_df"]
        counts = df["Classification"].value_counts()
        cols = st.columns(4)
        for col, label in zip(
            cols,
            ["Strongly Matched", "Moderately Matched", "Weakly Matched", "Missing"]
        ):
            col.metric(label, int(counts.get(label, 0)))

        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download Evidence Report",
            df.to_csv(index=False).encode("utf-8"),
            "evidence_analysis.csv",
            "text/csv"
        )


# =========================================================
# MODEL COMPARISON PAGE
# =========================================================

elif page == "⚖️ Model Comparison":
    st.title("⚖️ Model Comparison")
    st.caption("Compare TF-IDF, Static Word Embeddings and SBERT for each job.")

    result = st.session_state.analysis_result

    if result is None:
        st.info("Run an analysis from the Resume Analysis page first.")
    else:
        comparison_df = result.get("comparison_df")

        if comparison_df is not None and not comparison_df.empty:
            st.markdown("### Document-Level Comparison Across Jobs")
            st.dataframe(
                comparison_df,
                use_container_width=True,
                hide_index=True
            )

            plot_df = comparison_df.melt(
                id_vars=["Job Description"],
                value_vars=[
                    "TF-IDF (%)",
                    "Word Embeddings (%)",
                    "SBERT (%)"
                ],
                var_name="Model",
                value_name="Similarity (%)"
            )

            fig = px.bar(
                plot_df,
                x="Job Description",
                y="Similarity (%)",
                color="Model",
                barmode="group",
                color_discrete_sequence=[
                    "#a45be8", "#36bff0", "#35d49a"
                ],
                title="Similarity Scores by Model and Job Description"
            )
            fig.update_layout(
                height=480,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#eeeaff",
                xaxis_title="Job Description",
                yaxis_title="Cosine Similarity (%)",
                legend_title="Matching Model",
                margin=dict(t=55, b=100, l=20, r=20),
                hoverlabel=dict(
                    bgcolor="#211d40",
                    bordercolor="#51417e",
                    font=dict(
                        color="#ffffff",
                        size=13
                    )
                )
            )

            fig.update_xaxes(tickangle=-25)
            st.plotly_chart(fig, use_container_width=True)

            st.caption(
                "Each model uses a different text representation and score "
                "distribution. Compare the models' rankings as well as their "
                "scores; do not interpret similarity as a hiring probability."
            )

            

            st.download_button(
                "⬇️ Download Comparison Results",
                comparison_df.to_csv(index=False).encode("utf-8"),
                file_name="nexus_model_comparison.csv",
                mime="text/csv"
            )
        else:
            st.info("No comparison results are available. Run an analysis first.")


# =========================================================
# OVERALL INSIGHTS PAGE
# =========================================================

elif page == "📊 Overall Insights":
    st.title("📊 Overall Insights")
    result = st.session_state.analysis_result
    if result is None:
        st.info("Run an analysis from the Resume Analysis page first.")
    else:
        df = result["evidence_df"]
        counts = df["Classification"].value_counts()
        chart_data = pd.DataFrame({
            "Classification": [
                "Strongly Matched", "Moderately Matched",
                "Weakly Matched", "Missing"
            ],
            "Count": [
                int(counts.get("Strongly Matched", 0)),
                int(counts.get("Moderately Matched", 0)),
                int(counts.get("Weakly Matched", 0)),
                int(counts.get("Missing", 0))
            ]
        })
        st.bar_chart(chart_data.set_index("Classification"))
        st.markdown("### Areas that may need attention")
        missing = df[df["Classification"] == "Missing"]["Requirement"].tolist()
        weak = df[df["Classification"] == "Weakly Matched"]["Requirement"].tolist()
        if missing:
            st.write("**Requirements with no sufficiently similar evidence:**")
            st.write(", ".join(missing))
        if weak:
            st.write("**Requirements with weak evidence:**")
            st.write(", ".join(weak))
        if not missing and not weak:
            st.success("No weak or missing requirements were identified by the current thresholds.")


# =========================================================
# RESEARCH OVERVIEW PAGE
# =========================================================

elif page == "ℹ️ Research Overview":
    st.title("ℹ️ Research Overview")
    st.markdown("""
    ### Enhancing Resume–Job Description Matching Using Transformer-Based Semantic Similarity: A Comparative Study

    This research compares three document-level matching approaches:

    - **TF-IDF with cosine similarity:** a lexical similarity baseline.
    - **Static Word Embeddings:** average word-vector representation using spaCy.
    - **SBERT:** Transformer-based sentence/document semantic representation.

    ### Evidence-aware requirement analysis

    Each extracted job requirement is compared with sentences from the uploaded resume.
    The system displays the most similar supporting sentence and its detected resume section.
    A small section adjustment is applied to evidence from Projects, Experience and Internships.

    ### Classification thresholds

    | Adjusted similarity | Classification |
    |---|---|
    | 75% and above | Strongly Matched |
    | 60% to below 75% | Moderately Matched |
    | 45% to below 60% | Weakly Matched |
    | Below 45% | Missing |

    ### Research limitation

    Similarity scores and evidence labels are screening aids, not proof of a candidate's
    actual ability or an automatic hiring decision. The thresholds and requirement
    extraction rules require validation using manually annotated examples.
    """)
