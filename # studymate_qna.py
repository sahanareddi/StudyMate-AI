# studymate_qna.py

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---- Knowledge Base (Q&A Dataset) ----
data = {
    "question": [
        "What is Artificial Intelligence?",
        "What is Machine Learning?",
        "What is Deep Learning?",
        "What is Python used for?",
        "What is a Neural Network?"
    ],
    "answer": [
        "AI is the simulation of human intelligence in machines.",
        "ML is a subset of AI that allows machines to learn from data.",
        "Deep Learning is a type of ML using neural networks with many layers.",
        "Python is used for AI, web development, data science, and automation.",
        "A Neural Network is a computational model inspired by the human brain."
    ]
}

df = pd.DataFrame(data)

# ---- Vectorize Questions ----
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['question'])

def get_answer(user_question):
    user_vec = vectorizer.transform([user_question])
    similarity = cosine_similarity(user_vec, X)
    idx = similarity.argmax()
    return df['answer'][idx]

# ---- Example ----
while True:
    query = input("Ask StudyMate (or type 'exit'): ")
    if query.lower() == 'exit':
        break
    print("Answer:", get_answer(query))
    print()