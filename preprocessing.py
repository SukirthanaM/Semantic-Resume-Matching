
import re
import html
import pandas as pd


def clean_text(text):

    # Handle missing values
    if pd.isna(text):
        return ""

    # Convert text into string
    text = str(text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Decode HTML characters
    text = html.unescape(text)

    # Convert to lowercase
    text = text.lower()

    # Remove unnecessary special characters
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def preprocess_resume(resume):
    return clean_text(resume)


def preprocess_job_description(job_description):
    return clean_text(job_description)


if __name__ == "__main__":

    sample_resume = """
    Python Developer with 2 years of experience.
    Skills: Python, SQL, Machine Learning.
    """

    sample_job = """
    Looking for a Python Developer with SQL
    and Machine Learning knowledge.
    """

    print("Cleaned Resume:")
    print(preprocess_resume(sample_resume))

    print("\nCleaned Job Description:")
    print(preprocess_job_description(sample_job))
