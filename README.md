# Job Candidate Engine

## About the Project

Job Candidate Engine is a Python-based project developed to find suitable matches between candidates and job opportunities.

The project uses resume data and job descriptions to analyze text and identify relevant matches. It uses NLP techniques and TF-IDF to convert text into numerical features for comparing candidate profiles with job requirements.

## Features

- Resume data processing
- Job description analysis
- Data cleaning and preprocessing
- Text preprocessing using NLP
- TF-IDF vectorization
- Candidate and job matching
- Recommendation based on text similarity

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLP
- TF-IDF
- Jupyter Notebook

## Project Structure

```text
job_candidate/
│
├── app.py
├── data/
│   ├── UpdatedResumeDataSet.csv
│   ├── candidate_clean.csv
│   ├── job_clean.csv
│   └── naukri_com-job_sample.csv
│
├── models/
│   ├── candidate_matrix.pkl
│   ├── job_matrix.pkl
│   └── tfidf.pkl
│
├── notebooks/
│   └── project.ipynb
│
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Truptiparmar26/job_candidate_engine_project.git
```

Go to the project directory:

```bash
cd job_candidate_engine_project
```

Install the required libraries:

```bash
pip install -r req
```

## Run the Project

```bash
python app.py
```

## Datasets

The project uses resume and job-related datasets for processing and matching:

- Updated Resume Dataset
- Naukri Job Sample Dataset
- Cleaned Candidate Dataset
- Cleaned Job Dataset

## Project Goal

The main goal of this project is to make the recruitment process easier by helping identify candidates whose skills and experience are relevant to available job opportunities.

## Author

**Trupti Parmar**

GitHub: https://github.com/Truptiparmar26
