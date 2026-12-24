
import pandas as pd

# Load the resume dataset
resumes = pd.read_csv("datasets/Resume.csv")

# Load the job description dataset
jobs = pd.read_parquet(
    "datasets/train-00000-of-00001.parquet"
)

# Display resume dataset information
print("\n===== RESUME DATASET =====")
print("Shape:", resumes.shape)
print("Columns:", resumes.columns.tolist())
print(resumes.head(2))

# Display job description dataset information
print("\n===== JOB DESCRIPTION DATASET =====")
print("Shape:", jobs.shape)
print("Columns:", jobs.columns.tolist())
print(jobs.head(2))
