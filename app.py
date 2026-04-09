import streamlit as st
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from transformers import pipeline

# Load models
model = SentenceTransformer('all-MiniLM-L6-v2')
generator = pipeline("text-generation", model="gpt2")

# Data
documents = [
    "Decision fatigue occurs when a person makes too many decisions over time leading to reduced quality of decisions.",
    "People tend to make poorer decisions after a long session of decision making.",
    "Decision fatigue affects productivity, focus, and mental energy.",
    "Simplifying choices and taking breaks can reduce decision fatigue.",
    "Data analysis shows that repeated choices reduce cognitive performance over time."
]

# Create embeddings + FAISS
embeddings = model.encode(documents)
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

# Function
def ai_search(query):
    query_vector = model.encode([query])
    D, I = index.search(np.array(query_vector), k=2)

    results = [documents[i] for i in I[0]]
    context = " ".join(results)

    prompt = f"Explain clearly:\nContext: {context}\nQuestion: {query}\nAnswer:"

    response = generator(prompt, max_new_tokens=60)

    answer = response[0]['generated_text']
    answer = answer.split("Answer:")[-1].strip()

    return answer, results


# UI
st.title("🧠 Decision Fatigue AI Assistant")
st.caption("Analyze and understand decision-making behavior")

query = st.text_input("Ask your question:")

if query:
    with st.spinner("Analyzing your question..."):
        answer, sources = ai_search(query)

    st.subheader("💡 Answer:")
    st.write(answer)

    st.subheader("📄 Sources:")
    for i, s in enumerate(sources):
        st.markdown(f"**Source {i+1}:** {s}")