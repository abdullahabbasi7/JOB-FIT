# JobFit – Resume Skill Match Predictor

An NLP and machine learning project that compares a candidate's resume against a job description, works out a **Skill Match Score (%)**, lists matched and missing skills, and classifies the candidate as a **Good Fit** or **Poor Fit**. A Gradio web app lets you upload PDF resumes and job descriptions and get a result straight away.

> Final project for **Machine Learning (Lab)**, BS(AI)-5B, Department of Robotics & Artificial Intelligence, SZABIST University Islamabad.
> **Student:** Abdullah Iftikhar Abbasi (23108151) · **Submitted to:** Mr. Hasaan Khan

---

## Features

- **Text preprocessing:** lowercasing, cleanup, sentence and word tokenization, stopword removal and lemmatization (NLTK, with a scikit-learn fallback for offline use)
- **TF-IDF + Logistic Regression** classifier trained on resume–job description pairs
- **Skill extraction** against a skill bank of 90+ technical and business skills
- **Skill gap analysis:** matched skills and missing or weak skills
- **Skill Match Score (%)** that combines skill overlap, TF-IDF cosine similarity and the classifier's probability
- **PDF support:** reads text from uploaded PDFs with `pypdf`
- **Gradio interface** for interactive screening

## How the score is calculated

For job descriptions in the ML / data domain:

```
score = 0.45 × skill overlap + 0.30 × cosine similarity + 0.25 × classifier probability
```

For other domains:

```
score = 0.55 × skill overlap + 0.45 × cosine similarity
```

A score of **50% or more** is classified as **Good Fit**.

## Dataset

The notebook builds a balanced dataset of 200 labelled resume–job description pairs (100 Good Fit, 100 Poor Fit, including borderline cases). It is split **70% train / 20% validation / 10% test**, stratified by label, and the TF-IDF vectorizer is fit on the training split only to avoid data leakage.

To use your own data, set `CUSTOM_CSV_PATH` in the notebook to a CSV with the columns `job_description`, `resume_text` and `label` (1 = Good Fit, 0 = Poor Fit).

## Evaluation and visuals

The notebook reports accuracy, precision, recall and F1-score on the validation and test sets, and plots:

1. Confusion matrix (test set)
2. Predicted probability vs. actual label, with the 0.5 decision threshold
3. Top 20 feature importances (logistic regression coefficients)

## Getting started

```bash
git clone https://github.com/abdullahabbasi7/RESUME-SCREENING.git
cd RESUME-SCREENING
pip install -r requirements.txt
jupyter notebook JobFit_Resume_Skill_Match_Predictor.ipynb
```

Run the cells in order. The notebook also creates three sample PDFs (`sample_job_description.pdf`, `sample_candidate_cv_good.pdf`, `sample_candidate_cv_poor.pdf`) so you can try the Gradio app right away. The last cell starts the app inside the notebook.

## Tech stack

Python · scikit-learn · NLTK · pandas · NumPy · Matplotlib · Seaborn · pypdf · Gradio

## Project structure

```
RESUME-SCREENING/
├── JobFit_Resume_Skill_Match_Predictor.ipynb   # Full pipeline: data, preprocessing, model, evaluation, Gradio app
├── requirements.txt
└── README.md
```
