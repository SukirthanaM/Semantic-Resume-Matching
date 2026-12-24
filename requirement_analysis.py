import pandas as pd
import ast
import spacy
import re

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# =====================================
# 1. LOAD DATASETS
# =====================================

print("Loading datasets...")

resumes = pd.read_csv(
    "processed_data/cleaned_resumes.csv"
)

original_resumes = pd.read_csv(
    "datasets/Resume.csv"
)

jobs = pd.read_parquet(
    "datasets/train-00000-of-00001.parquet"
)

resumes = resumes.dropna(
    subset=["cleaned_resume"]
).copy()

jobs = jobs.dropna(
    subset=["job_description", "job_skill_set"]
).copy()

# Select first resume
resume = resumes.iloc[0]

# Retrieve original resume
original_resume = original_resumes[
    original_resumes["ID"].astype(str)
    == str(resume["ID"])
]

if original_resume.empty:
    raise ValueError("Original resume not found")

resume_text = str(
    original_resume["Resume_str"].iloc[0]
)

print("\nOriginal resume retrieved successfully!")

# Select a job from the same category
matching_jobs = jobs[
    jobs["category"].astype(str).str.lower()
    == str(resume["Category"]).lower()
]

if matching_jobs.empty:
    raise ValueError("No job found for resume category")

job = matching_jobs.iloc[0]

print("Resume Category:", resume["Category"])
print("Selected Job:", job["job_title"])


# =====================================
# 2. EXTRACT JOB REQUIREMENTS
# =====================================

raw_skills = job["job_skill_set"]

if isinstance(raw_skills, str):
    skills = ast.literal_eval(raw_skills)
else:
    skills = raw_skills

skills = list(dict.fromkeys(
    str(skill).strip().lower()
    for skill in skills
    if str(skill).strip()
))

print("\nTotal requirements extracted:", len(skills))


# =====================================
# 3. LOAD NLP MODELS
# =====================================

print("\nLoading SBERT model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Loading spaCy model...")

nlp = spacy.load("en_core_web_md")


# =====================================
# 4. RESUME SECTION DETECTION
# =====================================


# =====================================
# 4. RESUME SECTION DETECTION
# =====================================

print("\nDetecting resume sections...")

section_patterns = {
    "Summary": [
        "professional summary",
        "career objective",
        "summary",
        "objective"
    ],

    "Skills": [
        "technical skills",
        "key skills",
        "core competencies",
        "skills"
    ],

    "Experience": [
        "professional experience",
        "work experience",
        "employment history",
        "work history",
        "experience"
    ],

    "Education": [
        "academic background",
        "educational qualifications",
        "education"
    ],

    "Projects": [
        "academic projects",
        "personal projects",
        "projects"
    ],

    "Certifications": [
        "certifications",
        "certificates",
        "licenses"
    ],

    "Internships": [
        "internship experience",
        "internships"
    ],

    "Achievements": [
        "key achievements",
        "accomplishments",
        "highlights",
        "achievements"
    ]
}

# Create heading patterns
heading_list = []

for section, headings in section_patterns.items():
    for heading in headings:
        heading_list.append((heading, section))

# Check longer headings first
heading_list.sort(
    key=lambda x: len(x[0]),
    reverse=True
)

# Build regular expression
heading_regex = re.compile(
    r'(?i)(?<!\S)('
    + '|'.join(
        re.escape(heading)
        for heading, section in heading_list
    )
    + r')(?=\s{2,}|$)'
)

resume_sections = []
current_section = "Header"

lines = resume_text.splitlines()

for line in lines:

    line = line.replace("\t", " ").strip()

    if not line:
        continue

    # Find headings embedded in the line
    matches = list(heading_regex.finditer(line))

    last_position = 0

    for match in matches:

        # Text before the heading belongs to the previous section
        text_before = line[last_position:match.start()].strip()

        if text_before:

            doc = nlp(text_before)

            for sentence in doc.sents:

                sentence_text = sentence.text.strip()

                if len(sentence_text.split()) >= 3:

                    resume_sections.append({
                        "sentence": sentence_text,
                        "section": current_section
                    })

        # Identify the new section
        heading = match.group(1).lower()

        for name, section in heading_list:

            if name == heading:
                current_section = section
                break

        last_position = match.end()

    # Process remaining text after the last heading
    remaining_text = line[last_position:].strip()

    if remaining_text:

        doc = nlp(remaining_text)

        for sentence in doc.sents:

            sentence_text = sentence.text.strip()

            if len(sentence_text.split()) >= 3:

                resume_sections.append({
                    "sentence": sentence_text,
                    "section": current_section
                })


# Display detected sections
print("\n===== DETECTED RESUME SECTIONS =====")

for item in resume_sections:

    print(
        "Section:", item["section"],
        "| Sentence:", item["sentence"][:120]
    )

print(
    "\nTotal sentences detected:",
    len(resume_sections)
)



# =====================================
# 5. GENERATE RESUME SENTENCE EMBEDDINGS
# =====================================

print("\nGenerating resume sentence embeddings...")

# Exclude Header section from evidence matching
eligible_sections = [
    item for item in resume_sections
    if item["section"] != "Header"
]

sentences = [
    item["sentence"]
    for item in eligible_sections
]

if not sentences:

    raise ValueError(
        "No usable resume sentences were detected."
    )

sentence_embeddings = model.encode(
    sentences,
    convert_to_numpy=True
)

print("Sentence embeddings generated successfully!")


# =====================================
# 6. MATCH REQUIREMENTS WITH EVIDENCE
# =====================================

# =====================================
# 6. MATCH REQUIREMENTS WITH EVIDENCE
# =====================================

print("\nAnalysing individual requirements...")

results = []

for skill in skills:

    # Generate requirement embedding
    skill_embedding = model.encode(
        [skill],
        convert_to_numpy=True
    )

    # Compare requirement with resume sentences
    scores = cosine_similarity(
        skill_embedding,
        sentence_embeddings
    ).flatten()

    # Rank sentences from highest similarity
    ranked_indices = scores.argsort()[::-1]

    best_index = None

    for index in ranked_indices:

        candidate = sentences[index]
        section = eligible_sections[index]["section"]

        # Ignore very short sentences
        if len(candidate.split()) < 5:
            continue

        # Ignore job-title-only sentences
        title_words = [
            "administrator/",
            "manager",
            "associate",
            "analyst"
        ]

        action_words = [
            "managed",
            "developed",
            "created",
            "handled",
            "administered",
            "performed",
            "advises",
            "prepares",
            "assisted",
            "designed",
            "hired",
            "trained",
            "established"
        ]

        if (
            len(candidate.split()) < 8
            and any(
                word in candidate.lower()
                for word in title_words
            )
            and not any(
                action in candidate.lower()
                for action in action_words
            )
        ):
            continue

        best_index = index
        break

    # =================================
    # SELECT EVIDENCE
    # =================================

    if best_index is None:

        best_score = 0.0
        adjusted_score = 0.0
        evidence = "No relevant evidence found"
        evidence_section = "Not Found"

    else:

        best_score = float(scores[best_index])

        evidence = sentences[best_index]

        evidence_section = eligible_sections[
            best_index
        ]["section"]

        # Apply section adjustment
        if evidence_section in [
            "Projects",
            "Experience",
            "Work Experience",
            "Internships"
        ]:

            adjusted_score = min(
                1.0,
                best_score + 0.03
            )

        else:

            adjusted_score = best_score

    # =================================
    # CLASSIFICATION
    # =================================

    if adjusted_score >= 0.75:

        status = "Strongly Matched"

    elif adjusted_score >= 0.60:

        status = "Moderately Matched"

    elif adjusted_score >= 0.45:

        status = "Weakly Matched"

    else:

        status = "Missing"
        evidence = "No sufficiently similar evidence found"
        evidence_section = "Not Found"

    # =================================
    # STORE EVERY REQUIREMENT
    # =================================

    results.append({

        "Requirement": skill,

        "Similarity": round(
            best_score * 100, 2
        ),

        "Adjusted Similarity": round(
            adjusted_score * 100, 2
        ),

        "Classification": status,

        "Supporting Evidence": evidence,

        "Source Section": evidence_section
    })



# =====================================
# 7. DISPLAY RESULTS
# =====================================

result_df = pd.DataFrame(results)

print("\n===== EVIDENCE-BASED ANALYSIS =====")

print("Resume Category:", resume["Category"])

print("Job Title:", job["job_title"])

print(
    result_df.to_string(index=False)
)


# =====================================
# 8. GENERATE IMPROVEMENT SUGGESTIONS
# =====================================

print("\n===== RESUME IMPROVEMENT SUGGESTIONS =====")

missing = result_df[
    result_df["Classification"] == "Missing"
]

weak = result_df[
    result_df["Classification"] == "Weakly Matched"
]

for _, row in missing.iterrows():

    print(
        f"- Consider adding genuine evidence of "
        f"{row['Requirement']} if you have this experience."
    )

for _, row in weak.iterrows():

    print(
        f"- Provide clearer evidence of "
        f"{row['Requirement']} if applicable."
    )


# =====================================
# 9. SAVE RESULTS
# =====================================

result_df.to_csv(
    "processed_data/evidence_analysis.csv",
    index=False
)

print(
    "\nEvidence analysis saved successfully!"
)
