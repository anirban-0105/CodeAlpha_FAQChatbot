import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

faq_questions = [
    "What is AI?",
    "What is Machine Learning?",
    "What is Python?",
    "What is Data Science?",
    "What is Deep Learning?"
]

faq_answers = [
    "AI is Artificial Intelligence.",
    "Machine Learning is a subset of AI.",
    "Python is a programming language.",
    "Data Science is the analysis of data.",
    "Deep Learning uses neural networks."
]

st.title("FAQ Chatbot")

user_question = st.text_input("Ask a Question")

if user_question:
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(faq_questions + [user_question])

    similarity = cosine_similarity(vectors[-1], vectors[:-1])

    best_match = similarity.argmax()

    st.success(faq_answers[best_match])