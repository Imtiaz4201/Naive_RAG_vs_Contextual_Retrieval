# Naive RAG vs Contextual Retrieval

A domain-specific QA system built on **Chapter 5: Vector Semantics and Embeddings** (Jurafsky & Martin, SLP3<sup>1</sup>).  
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
Open WebApp.py from app folder and insert API key in line #206 | API_KEY = "" # insert model API key here<br> 
and run bellow command in Ternimal (MAC) or CMD (Windows)
```bash
cd ./app 
streamlit run WebApp.py
```

---
## Results
![Evaluation Table](res.png)

## Discussion

**Overall scores** are strong for a slide-based RAG system — ROUGE-1 of 0.50 is a solid result given the source material is PowerPoint bullet points rather than full prose.

**Why Naive RAG scores slightly higher overall:**  
The source material consists of short, self-contained PowerPoint slides whose raw text closely matches the ground truth answers lexically. Contextual Retrieval prepends LLM-generated summary sentences which, while improving semantic retrieval quality, introduce paraphrasing that reduces exact lexical overlap as measured by ROUGE.

**Why Contextual Retrieval is still valuable:**  
Looking at the per-question breakdown, Contextual Retrieval outperforms Naive RAG on questions that require broader context to answer correctly (e.g., synonymy +0.112, semantic field +0.057, word relatedness +0.056). These are questions where an isolated slide bullet is ambiguous without surrounding context — exactly the scenario that Contextual Retrieval is designed to address.

**Limitations of ROUGE as a metric:**  
ROUGE measures lexical overlap and penalises semantically correct answers that are worded differently from the ground truth. A model that correctly answers a question using synonymous phrasing will score low even if the answer is accurate. Semantic similarity metrics (BERTScore, STS) would give a more representative picture of true answer quality.

**In a longer document corpus** (e.g., full textbook chapters), Contextual Retrieval would be expected to outperform Naive RAG more clearly, as demonstrated in the original [Anthropic Contextual Retrieval study](https://www.anthropic.com/engineering/contextual-retrieval)<sup>2</sup>.

---

## ChatBot UI
![Evaluation Table](UI.png)

## References
- 1. Jurafsky, D. & Martin, J.H. (2023). *Speech and Language Processing* (3rd ed.). Chapter 5: Vector Semantics and Embeddings. https://web.stanford.edu/~jurafsky/slp3/
- 2. Anthropic. (2024). *Contextual Retrieval*. https://www.anthropic.com/engineering/contextual-retrieval
- 3. Groq. *LLaMA 3.1 8B Instant*. https://console.groq.com
