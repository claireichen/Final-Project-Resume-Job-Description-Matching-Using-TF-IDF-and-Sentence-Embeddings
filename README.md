# Resume–Job Description Matching Using TF-IDF

## Project Overview
This project builds a machine learning pipeline that matches resumes to job descriptions using text similarity. The main method uses TF-IDF vectorization and cosine similarity to score how well each resume matches each job posting. The project also includes evaluation metrics such as accuracy, precision, recall, F1 score, threshold tuning, ranking evaluation, and visualizations.

## Files in This Repository
- `resume_job_matching_final.ipynb` – main notebook containing preprocessing, model pipeline, evaluation, and plots
- `resumes.csv` – resume dataset
- `jobs.csv` – job description dataset
- `labeled_pairs.csv` – labeled resume-job pairs for evaluation
- `tfidf_resume_job_matches.csv` – output file containing similarity scores for resume-job matches

## How to Run
1. Install required packages:
```bash
pip install -r requirements.txt
