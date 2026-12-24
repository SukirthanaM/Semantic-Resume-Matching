
import pandas as pd
import numpy as np
import spacy

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from scipy.stats import spearmanr

# Load datasets
resumes = pd.read_csv("processed_data/cleaned_resumes.csv")
jobs = pd.read_csv("processed_data/cleaned_jobs.csv")

# Select first resume
resume_text = resumes["cleaned_resume"].iloc[0]

job_texts = jobs["cleaned_description"].fillna("").tolist()

# =====================================
# 1. TF-IDF MATCHING
# =====================================

print("Calculating TF-IDF scores...")

all_texts = [resume_text] + job_texts

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    max_features=10000
)

tfidf_matrix = vectorizer.fit_transform(all_texts)

tfidf_scores = cosine_similarity(
    tfidf_matrix[0:1],
    tfidf_matrix[1:]
).flatten() * 100

# =====================================
# 2. STATIC WORD EMBEDDINGS
# =====================================

print("\nCalculating Word Embedding scores...")

nlp = spacy.load("en_core_web_md")

def get_embedding(text):
    doc = nlp(str(text))

    vectors = [
        token.vector for token in doc
        if token.has_vector
        and not token.is_space
        and not token.is_punct
    ]

    if not vectors:
        return np.zeros(nlp.vocab.vectors_length)

    return np.mean(vectors, axis=0)

resume_vector = get_embedding(resume_text)

job_vectors = np.array([
    get_embedding(text) for text in job_texts
])

word_scores = cosine_similarity(
    resume_vector.reshape(1, -1),
    job_vectors
).flatten() * 100

# =====================================
# 3. SBERT MATCHING
# =====================================

print("\nCalculating SBERT scores...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

resume_embedding = model.encode([resume_text])

job_embeddings = model.encode(
    job_texts,
    batch_size=32,
    show_progress_bar=True
)

sbert_scores = cosine_similarity(
    resume_embedding,
    job_embeddings
).flatten() * 100

# =====================================
# 4. COMPARATIVE ANALYSIS
# =====================================

results = jobs[
    ["job_id", "job_title", "category"]
].copy()

results["TFIDF_Score"] = tfidf_scores
results["Word_Embedding_Score"] = word_scores
results["SBERT_Score"] = sbert_scores

# Calculate individual rankings
for column, rank_column in [
    ("TFIDF_Score", "TFIDF_Rank"),
    ("Word_Embedding_Score", "Word_Embedding_Rank"),
    ("SBERT_Score", "SBERT_Rank")
]:
    results[rank_column] = (
        results[column]
        .rank(ascending=False, method="min")
        .astype(int)
    )

# Display top 10 results for each method
for method, score_column, rank_column in [
    ("TF-IDF", "TFIDF_Score", "TFIDF_Rank"),
    ("WORD EMBEDDINGS", "Word_Embedding_Score",
     "Word_Embedding_Rank"),
    ("SBERT", "SBERT_Score", "SBERT_Rank")
]:

    print(f"\n===== TOP 10 {method} MATCHES =====")

    print(
        results.sort_values(rank_column)[
            ["job_title", score_column, rank_column]
        ].head(10).to_string(index=False)
    )

# =====================================
# 5. SPEARMAN RANK CORRELATION
# =====================================

print("\n===== RANK CORRELATION =====")

methods = [
    ("TF-IDF", "TFIDF_Score"),
    ("Word Embeddings", "Word_Embedding_Score"),
    ("SBERT", "SBERT_Score")
]

for i in range(len(methods)):
    for j in range(i + 1, len(methods)):

        name1, col1 = methods[i]
        name2, col2 = methods[j]

        correlation, p_value = spearmanr(
            results[col1],
            results[col2]
        )

        print(f"\n{name1} vs {name2}")
        print("Correlation:", round(correlation, 4))
        print("P-value:", f"{p_value:.6e}")

# Save results
results.to_csv(
    "processed_data/comparison_results.csv",
    index=False
)

print("\nAll three algorithms compared successfully!")
print("Results saved in processed_data/comparison_results.csv")
