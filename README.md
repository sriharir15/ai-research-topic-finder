# AI Research Topic Finder
Task AI-PR-013, Data Alcott Systems internship. Author: Sri Hari (DAS014361)

Finds trending research topics and recommends papers using NLP.

## Features
Text preprocessing (NLTK), TF-IDF keyword extraction, LDA topic modelling, K-Means clustering,
keyword and yearly trends, cosine-similarity recommendations, domain filter, research gap ideas,
report export, Streamlit dashboard.

## Setup
    python -m venv venv
    venv\Scripts\activate          # Windows
    source venv/bin/activate       # Mac/Linux
    pip install -r requirements.txt

## Run
    python topic_finder.py         # command line
    streamlit run app.py           # dashboard at http://localhost:8501
