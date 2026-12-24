
import pandas as pd
from preprocessing import clean_text

# Load datasets
resumes = pd.read_csv("datasets/Resume.csv")
jobs = pd.read_parquet("datasets/train-00000-of-00001.parquet")

print("Processing resumes...")

# Remove missing resume text
resumes = resumes.dropna(subset=["Resume_str"]).copy()

# Clean resume text
resumes["cleaned_resume"] = resumes["Resume_str"].apply(clean_text)

# Select required columns
resumes = resumes[["ID", "Category", "cleaned_resume"]]

print("Processing job descriptions...")

# Remove missing job descriptions
jobs = jobs.dropna(subset=["job_description"]).copy()

# Clean job descriptions
jobs["cleaned_description"] = jobs["job_description"].apply(clean_text)

# Clean job skill sets
jobs["cleaned_skills"] = jobs["job_skill_set"].apply(
    lambda x: clean_text(" ".join(x) if isinstance(x, list) else str(x))
)

# Select required columns
jobs = jobs[
    ["job_id", "category", "job_title",
     "cleaned_description", "cleaned_skills"]
]

# Create output folder
import os
os.makedirs("processed_data", exist_ok=True)

# Save processed datasets
resumes.to_csv("processed_data/cleaned_resumes.csv", index=False)
jobs.to_csv("processed_data/cleaned_jobs.csv", index=False)

print("\nPreprocessing completed successfully!")

print("Total resumes:", len(resumes))
print("Total job descriptions:", len(jobs))

print("\nSample cleaned resume:")
print(resumes["cleaned_resume"].iloc[0][:300])

print("\nSample cleaned job description:")
print(jobs["cleaned_description"].iloc[0][:300])
