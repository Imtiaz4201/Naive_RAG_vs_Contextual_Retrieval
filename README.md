# Naive RAG vs Contextual Retrieval

A domain-specific QA system built on **Chapter 5: Vector Semantics and Embeddings** (Jurafsky & Martin, SLP3).  
Implements and compares two retrieval strategies — **Naive RAG** and **Contextual Retrieval** — with a Streamlit chatbot frontend.

---
## 📋 Table of Contents
- [Overview](#overview)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Results](#results)
- [Discussion](#discussion)
- [ChatBot UI](#streamlit-chatbot)
- [References](#References)
---

## Overview

RAG (Retrieval-Augmented Generation) enhances LLM responses by retrieving relevant document chunks at query time. This project compares:

| Method | Description |
|---|---|
| **Naive RAG** | Embeds raw slide chunks and retrieves the top-K most similar |
| **Contextual Retrieval** | Prepends each chunk with an LLM-generated context description before embedding, improving retrieval quality |

**Models used:**

| Component | Model |
|---|---|
| Retriever | `sentence-transformers/all-MiniLM-L6-v2` |
| Generator (enrichment + QA) | `llama-3.1-8b-instant` via [Groq API](https://console.groq.com) (free) |
---
## Project Structure

```
├── main.ipynb                         
├── app/
│   ├── WebApp.py                       # Streamlit chatbot
│  └── saved_model/
│       ├── ctx_index.faiss             # Contextual Retrieval FAISS index
│       ├── naive_index.faiss           # Naive RAG FAISS index
│       ├── contextual_chunks.pkl       # Enriched chunks with metadata
│       └── chunks.pkl                  # Raw chunks with metadata
├── answer/
│   └── answer.json   # 20 QA evaluation pairs
│── requirements.txt
└── README.md
```
---

## Setup

### 1. Clone the repository
```bash
git clone https://github.com/..../repo.git
cd repo
```

### 2. Get a free Groq API key
Sign up at [console.groq.com](https://console.groq.com) — no credit card required.

### 3. Run the notebook
Open `main.ipynb` in Google Colab (T4 GPU recommended).

Install dependencies:
```
pip install -r requirements.txt
```

Add your Groq API key in the notebook:
```python
groq_client = Groq(api_key="YOUR_GROQ_API_KEY_HERE")
```

### 4. Run the Streamlit app
```bash
cd app
pip install -r requirements.txt
export GROQ_API_KEY=your_key_here
streamlit run app.py
```

---
