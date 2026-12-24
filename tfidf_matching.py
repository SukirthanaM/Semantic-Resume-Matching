
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def match_resume_with_jobs(resume_text, jobs_df, top_n=5):

    # Get job descriptions
    job_texts = jobs_df["cleaned_description"].fillna("").tolist()

    # Combine resume and job descriptions
    all_texts = [resume_text] + job_texts

    # Convert text into TF-IDF vectors
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=10000
    )

    tfidf_matrix = vectorizer.fit_transform(all_texts)

    # Calculate cosine similarity
    scores = cosine_similarity(
        tfidf_matrix[0:1],
        tfidf_matrix[1:]
    ).flatten()

    # Store results
    results = jobs_df[
        ["job_id", "job_title", "category"]
    ].copy()

    results["tfidf_score"] = scores * 100

    # Sort jobs by matching score
    results = results.sort_values(
        by="tfidf_score",
        ascending=False
    )

    return results.head(top_n)


if __name__ == "__main__":

    # Load processed datasets
    resumes = pd.read_csv(
        "processed_data/cleaned_resumes.csv"
    )

    jobs = pd.read_csv(
        "processed_data/cleaned_jobs.csv"
    )

    # Select first resume for testing
    resume_text = resumes["cleaned_resume"].iloc[0]

    # Match resume with jobs
    results = match_resume_with_jobs(
        resume_text,
        jobs,
        top_n=5
    )

    print("\n===== TOP 5 TF-IDF JOB MATCHES =====")
    print(results.to_string(index=False))
