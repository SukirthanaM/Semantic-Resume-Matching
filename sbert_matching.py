
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


def match_resume_with_jobs(resume_text, jobs_df, model, top_n=5):

    # Get job descriptions
    job_texts = jobs_df["cleaned_description"].fillna("").tolist()

    # Convert resume into an embedding
    resume_embedding = model.encode(
        [resume_text],
        convert_to_numpy=True
    )

    # Convert job descriptions into embeddings
    job_embeddings = model.encode(
        job_texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    # Calculate semantic similarity
    scores = cosine_similarity(
        resume_embedding,
        job_embeddings
    ).flatten()

    # Store results
    results = jobs_df[
        ["job_id", "job_title", "category"]
    ].copy()

    results["sbert_score"] = scores * 100

    # Sort by matching score
    results = results.sort_values(
        by="sbert_score",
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

    # Load pre-trained SBERT model
    print("Loading SBERT model...")

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    # Select first resume
    resume_text = resumes["cleaned_resume"].iloc[0]

    # Match resume with jobs
    print("\nComparing resume with job descriptions...")

    results = match_resume_with_jobs(
        resume_text,
        jobs,
        model,
        top_n=5
    )

    print("\n===== TOP 5 SBERT JOB MATCHES =====")
    print(results.to_string(index=False))
