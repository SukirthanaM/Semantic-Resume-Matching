
import pandas as pd
import spacy
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Load datasets
resumes = pd.read_csv("processed_data/cleaned_resumes.csv")
jobs = pd.read_csv("processed_data/cleaned_jobs.csv")

# Load spaCy word embedding model
print("Loading word embedding model...")

nlp = spacy.load("en_core_web_md")


# Convert text into average word embedding
def get_embedding(text):

    doc = nlp(str(text))

    vectors = [
        token.vector
        for token in doc
        if token.has_vector
        and not token.is_space
        and not token.is_punct
    ]

    if len(vectors) == 0:
        return np.zeros(nlp.vocab.vectors_length)

    return np.mean(vectors, axis=0)


# Select first resume
resume_text = resumes["cleaned_resume"].iloc[0]

# Get job descriptions
job_texts = jobs["cleaned_description"].fillna("").tolist()

print("Generating resume embedding...")

resume_embedding = get_embedding(resume_text)

print("Generating job embeddings...")

job_embeddings = np.array([
    get_embedding(text)
    for text in job_texts
])

# Calculate cosine similarity
scores = cosine_similarity(
    resume_embedding.reshape(1, -1),
    job_embeddings
).flatten() * 100

# Store results
results = jobs[
    ["job_id", "job_title", "category"]
].copy()

results["word_embedding_score"] = scores

# Rank jobs
results = results.sort_values(
    by="word_embedding_score",
    ascending=False
)

# Display top 10 matches
print("\n===== TOP 10 WORD EMBEDDING MATCHES =====")

print(
    results.head(10).to_string(index=False)
)

# Save results
results.to_csv(
    "processed_data/word_embedding_results.csv",
    index=False
)

print("\nWord embedding results saved successfully!")
