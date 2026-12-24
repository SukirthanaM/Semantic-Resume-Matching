## Enhancing Resume–Job Description Matching Using Transformer-Based Semantic Similarity: A Comparative Study
An AI-powered resume–job description matching system that uses Natural Language Processing (NLP) and semantic similarity techniques to analyse resumes, compare them with job descriptions, rank candidates, and identify relevant skills and skill gaps using multiple machine learning and transformer-based approaches.
## About
<!--Detailed Description about the project-->
Enhancing Resume–Job Description Matching Using Transformer-Based Semantic Similarity is a project developed to improve the traditional resume screening process using Artificial Intelligence and Natural Language Processing.

Traditional resume screening methods mainly depend on keyword matching, which may fail to identify relevant candidates when different words are used to describe similar skills or qualifications.

This project addresses this limitation by implementing and comparing three approaches: TF-IDF with Cosine Similarity, Word Embeddings using spaCy, and Sentence-BERT (SBERT).

The system extracts information from uploaded resumes, analyses job descriptions, calculates similarity scores, and ranks resumes based on their relevance. It also performs requirement-level analysis by identifying Strong, Moderate, Weak, and Missing requirements and displaying supporting evidence from resumes.

The application is developed using Streamlit and provides interactive visualizations, model comparisons, and downloadable analysis results.

## Features
<!--List the features of the project as shown below-->
- Implements three different resume matching approaches: TF-IDF, Word Embeddings, and SBERT.
- Uses transformer-based semantic similarity to understand the contextual meaning of text.
- Supports PDF, DOCX, and TXT resume formats.
- Automatically extracts and preprocesses resume content.
- Calculates similarity scores using Cosine Similarity.
- Compares one resume against multiple job descriptions.
- Ranks job descriptions based on model-wise matching scores.
- Performs requirement-level analysis.
- Classifies requirements as Strong, Moderate, Weak, and Missing.
- Identifies relevant supporting evidence from resumes.
- Provides interactive charts and visual comparisons.
- Allows users to download analysis results in CSV format.
- Uses Streamlit as a framework for interactive web application deployment.
## Requirements

- **Operating System:** Requires a 64-bit operating system such as Windows 10/11 or Ubuntu.
- **Programming Language:** Python 3.11 or a compatible version.
- **Development Environment:** Visual Studio Code (VS Code) for coding, debugging, and application development.
- **Application Framework:** Streamlit for developing and deploying the interactive web application.
- **Machine Learning Libraries:** Scikit-learn for TF-IDF vectorization and similarity calculations.
- **Natural Language Processing:** spaCy for text processing and word embeddings.
- **Transformer Model:** Sentence-BERT (SBERT), using the `all-MiniLM-L6-v2` model for generating semantic sentence embeddings.
- **Data Processing Libraries:** Pandas and NumPy for data manipulation and numerical operations.
- **Visualization Libraries:** Plotly and Matplotlib for displaying matching results and analytical insights.
- **Document Processing Libraries:** PyMuPDF and python-docx for extracting text from PDF and DOCX files.
- **Additional Dependencies:** PyArrow and other required Python packages listed in `requirements.txt`.
- **Version Control:** Git and GitHub for source code management and collaborative development.

## System Architecture
<!--Embed the system architecture diagram as shown below-->

![Screenshot 2023-11-25 133637](https://github.com/<<yourusername>>/Hand-Gesture-Recognition-System/assets/75235455/a60c11f3-0a11-47fb-ac89-755d5f45c995)


## Output

<!--Embed the Output picture at respective places as shown below as shown below-->
#### Output1 - Application Dashboard
<img width="1917" height="1136" alt="image" src="https://github.com/user-attachments/assets/e99c0c0a-55ee-468c-8baa-43799c0f1e0d" />

#### Output2 - Resume Analysis
<img width="1917" height="1133" alt="image" src="https://github.com/user-attachments/assets/2d43228a-9fcb-47c8-a31e-ff450b068027" />

#### Output3 - Requirement Analysis
<img width="1917" height="1131" alt="image" src="https://github.com/user-attachments/assets/760e8c03-157f-419e-8971-43a0068632a6" />

#### Output4 - Job Description Ranking
<img width="1917" height="1136" alt="image" src="https://github.com/user-attachments/assets/5304b2a5-d0d7-465a-8915-17f5659ea55e" />

#### Output5 - Model Comparison
<img width="1905" height="1136" alt="image" src="https://github.com/user-attachments/assets/603796c7-bf24-4dcb-9af3-3c4bd274ef47" />

#### Output6 - Overall Insights
<img width="1917" height="1125" alt="image" src="https://github.com/user-attachments/assets/76202c36-946d-4021-a7a4-ad325349a827" />

## Note 
Similarity scores represent textual relevance and do not indicate a candidate's probability of being hired. The system is intended to support resume analysis and job matching, not replace human recruitment decisions.

## Results and Impact
<!--Give the results and impact as shown below-->
The proposed system improves the resume screening process by combining traditional keyword-based matching with word embeddings and transformer-based semantic similarity.

The comparison of TF-IDF, spaCy Word Embeddings, and Sentence-BERT helps analyse how different NLP approaches identify relevant information between resumes and job descriptions.

The requirement-level analysis provides additional insights by identifying matching skills, missing requirements, and supporting evidence from candidate resumes.

This project demonstrates the potential of Artificial Intelligence and Natural Language Processing in developing intelligent recruitment support systems, making resume analysis more efficient, transparent, and informative.

## Articles published / References
1. N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks," Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing, 2019.
2. K. S. Jones, "A Statistical Interpretation of Term Specificity and Its Application in Retrieval," Journal of Documentation, vol. 28, no. 1, pp. 11–21, 1972.
3. J. Ramos, "Using TF-IDF to Determine Word Relevance in Document Queries," Proceedings of the First Instructional Conference on Machine Learning, 2003.
4. Honnibal, M., & Montani, I. (2017). spaCy 2: Natural language understanding with Bloom embeddings, convolutional neural networks and incremental parsing.


