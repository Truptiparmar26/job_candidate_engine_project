import streamlit as st
import pandas as pd
import pickle
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Job & Candidate Engine")

st.title("Job Match AI")
st.write("job and candidate recommendation system")

jobs = pd.read_csv("data/job_clean.csv")
candidate = pd.read_csv("data/candidate_clean.csv")

tfidf = pickle.load(open("models/tfidf.pkl","rb"))
job_matrix = pickle.load(open("models/job_matrix.pkl","rb"))
candidate_matrix = pickle.load(open("models/candidate_matrix.pkl","rb"))

menu = st.sidebar.selectbox("Select Option",["Home","Find Jobs","Find Candidate"])

if menu == "Home":
    st.header("Welcome to JobMatch AI")

    st.write("Total Jobs:",len(jobs))
    st.write("Total Candidate:",len(candidate))

    st.subheader("Features")
    st.write("1. Find matching Jobs")
    st.write("2. Find matching Candidate")
    st.write("3. TF-IDF Vectorization")
    st.write("4. Cosine Similarity")

elif menu == "Find Jobs":
    st.subheader("Find Matching Jobs")
    resume = st.text_area("Enter your Resume Details")

    if st.button("Recommend jobs"):
        if resume.strip() == "":
            st.warning("Please Enter Resume Details...")
        else:
            resume_vector = tfidf.transform([resume.lower()])
            score = cosine_similarity(resume_vector,job_matrix).flatten()
            top_jobs = score.argsort()[-5:][::-1]
            
            st.subheader("Top 5 Jobs")
            for i in top_jobs:
                st.write("###",jobs.iloc[i]['jobtitle'])
                st.write("Company:",jobs.iloc[i]['company'])
                st.write("Similarity:",round(score[i]*100,2),"%\n")

elif menu == "Find Candidate":
    st.header("Find Matching Candidates")
    
    job_index = st.selectbox("Select Job",range(len(jobs)),format_func=lambda i:jobs.iloc[i]['jobtitle'])
    
    if st.button("Recommend Candidate"):
        score = cosine_similarity(job_matrix[job_index],candidate_matrix).flatten()
        top_candidates = score.argsort()[-5:][::-1]

        st.subheader("Top 5 Candidates")
        for i in top_candidates:
            st.write('###',i+1)
            st.write('Category',candidate.iloc[i]['category'])
            st.write('similarity',round(score[i]*100,2),"%\n")

st.write("JobMatch AI | Python | Streamlit | Machine Learning")