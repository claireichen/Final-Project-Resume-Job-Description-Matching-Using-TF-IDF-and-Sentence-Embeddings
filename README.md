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

```
2. Launch Jupyter Notebook:
```bash
   jupyter notebook
```
3. Open:
```bash
resume_job_matching_final.ipynb
```

## Required Packages
- pandas
- scikit-learn
- matplotlib
- jupyter
- notebook

## Project Pipeline
1. Load resume and job description CSV files
2. Clean and preprocess text
3. Convert text to TF-IDF vectors
4. Computer cosine similarity between resumes and jobs
5. Rank jobs for each resume and resumes for each job
6. Evaluate predictions using labeled data
7. Visualize results with plots
