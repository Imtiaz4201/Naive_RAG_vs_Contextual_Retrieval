import os
import re
import pickle
import faiss
import numpy as np
import streamlit as st
from groq import Groq
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="NLP RAG Chatbot", page_icon="📖", layout="wide")

# Custom CSS
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

* { font-family: 'IBM Plex Sans', sans-serif; }

/* Background */
.stApp {
    background-color: #0f1117;
    color: #e0e0e0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #161b27;
    border-right: 1px solid #2a2f3e;
}
section[data-testid="stSidebar"] * { color: #c0c8d8 !important; }

/* Header */
.app-header {
    padding: 1.5rem 0 1rem 0;
    border-bottom: 1px solid #2a2f3e;
    margin-bottom: 1.5rem;
}
.app-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.6rem;
    font-weight: 600;
    color: #7eb8f7;
    letter-spacing: -0.5px;
}
.app-subtitle {
    font-size: 0.82rem;
    color: #5a6478;
    margin-top: 0.2rem;
    font-family: 'IBM Plex Mono', monospace;
}

/* Chat messages */
.msg-user {
    background: #1c2333;
    border: 1px solid #2a3550;
    border-radius: 12px 12px 2px 12px;
    padding: 0.9rem 1.1rem;
    margin: 0.5rem 0 0.5rem 3rem;
    color: #d0daf0;
    font-size: 0.92rem;
    line-height: 1.6;
}
.msg-assistant {
    background: #141a24;
    border: 1px solid #233044;
    border-left: 3px solid #7eb8f7;
    border-radius: 2px 12px 12px 12px;
    padding: 0.9rem 1.1rem;
    margin: 0.5rem 3rem 0.5rem 0;
    color: #c8d8f0;
    font-size: 0.92rem;
    line-height: 1.6;
}
.msg-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}
.msg-label-user      { color: #4a90d9; }
.msg-label-assistant { color: #7eb8f7; }

/* Source chips */
.source-header {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    color: #4a6080;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin: 0.6rem 0 0.4rem 0;
}
.source-chip {
    display: inline-block;
    background: #1a2235;
    border: 1px solid #2a3a55;
    border-radius: 4px;
    padding: 0.25rem 0.6rem;
    margin: 0.2rem 0.2rem 0 0;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.72rem;
    color: #6a90c0;
}
.source-text {
    background: #111827;
    border: 1px solid #1e2d45;
    border-radius: 6px;
    padding: 0.6rem 0.8rem;
    margin-top: 0.3rem;
    font-size: 0.78rem;
    color: #7a8fa8;
    line-height: 1.5;
    font-family: 'IBM Plex Mono', monospace;
}

/* Chat input override */
.stChatInput textarea {
    background-color: #161b27 !important;
    border: 1px solid #2a3550 !important;
    color: #d0daf0 !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    border-radius: 8px !important;
}

/* Metric cards */
.metric-card {
    background: #161b27;
    border: 1px solid #2a2f3e;
    border-radius: 8px;
    padding: 0.8rem 1rem;
    text-align: center;
}
.metric-value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.3rem;
    font-weight: 600;
    color: #7eb8f7;
}
.metric-label {
    font-size: 0.72rem;
    color: #4a6080;
    margin-top: 0.1rem;
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* Expander */
.streamlit-expanderHeader {
    background-color: #161b27 !important;
    border: 1px solid #2a2f3e !important;
    border-radius: 6px !important;
    color: #6a90c0 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.78rem !important;
}

/* Scrollable chat area */
.chat-container {
    max-height: 62vh;
    overflow-y: auto;
    padding-right: 0.5rem;
}

/* Status badge */
.status-badge {
    display: inline-block;
    background: #0d2010;
    border: 1px solid #1a4020;
    border-radius: 20px;
    padding: 0.15rem 0.7rem;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    color: #4caf50;
}
</style>
""",
    unsafe_allow_html=True,
)

#  Config
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GEN_MODEL = "llama-3.1-8b-instant"
CHAPTER_TITLE = "Vector Semantics and Embeddings (Chapter 5)"
TOP_K = 3
SAVE_PATH = os.path.join(os.path.dirname(os.getcwd()), "saved_model")


# Load Resources
@st.cache_resource(show_spinner="Loading indexes and models...")
def load_resources():
    embedder = SentenceTransformer(EMBED_MODEL)

    ctx_index = faiss.read_index(os.path.join(SAVE_PATH, "ctx_index.faiss"))

    with open(os.path.join(SAVE_PATH, "contextual_chunks.pkl"), "rb") as f:
        contextual_chunks = pickle.load(f)

    return embedder, ctx_index, contextual_chunks


embedder, ctx_index, contextual_chunks = load_resources()

#  Groq Client
API_KEY = "" # insert model API key here
groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY", API_KEY))


# Core Functions
def retrieve(query, index, chunk_list, k=TOP_K):
    q_emb = embedder.encode([query], convert_to_numpy=True)
    q_emb = q_emb / np.linalg.norm(q_emb, axis=1, keepdims=True)
    _, idxs = index.search(q_emb, k)
    return [chunk_list[i] for i in idxs[0]]


def generate_answer(context, question):
    system_msg = (
        "You are a helpful assistant for the course on Vector Semantics and Embeddings. "
        "Answer the question using only the provided context. "
        "Be concise and factual."
    )
    user_msg = f"Context:\n{context[:1500]}\n\n" f"Question: {question}\n\n" f"Answer:"
    response = groq_client.chat.completions.create(
        model=GEN_MODEL,
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        temperature=0,
        max_tokens=200,
    )
    return response.choices[0].message.content.strip()


def ask(question):
    """Retrieve contextual chunks and generate answer."""
    retrieved = retrieve(question, ctx_index, contextual_chunks)
    context = "\n\n---\n\n".join(c["enriched_text"] for c in retrieved)
    answer = generate_answer(context, question)
    return answer, retrieved


#  Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")

    st.markdown(
        f"""
    <div class='metric-card'>
        <div class='metric-value'>RAG</div>
        <div class='metric-label'>Method</div>
    </div>
    """,
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f"""
        <div class='metric-card'>
            <div class='metric-value'>{TOP_K}</div>
            <div class='metric-label'>Top-K</div>
        </div>
        """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
        <div class='metric-card'>
            <div class='metric-label'>Contextual</div>
            <div class='metric-label'>Retrieval</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Models**")
    st.markdown(
        f"""
    <div style='font-family: IBM Plex Mono, monospace; font-size: 0.72rem; color: #4a6080; line-height: 2;'>
        🔵 Generator<br>
        <span style='color:#7eb8f7'>{GEN_MODEL}</span><br><br>
        🟢 Retriever<br>
        <span style='color:#7eb8f7'>all-MiniLM-L6-v2</span>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Chapter**")
    st.markdown(
        f"""
    <div style='font-size:0.78rem; color:#5a7090; line-height:1.5;'>
        {CHAPTER_TITLE}
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        f"""
    <div style='text-align:center'>
        <span class='status-badge'>● ONLINE</span>
    </div>
    """,
        unsafe_allow_html=True,
    )


#  Main
st.markdown(
    """
<div class='app-header'>
    <div class='app-title'>📖 NLP RAG Chatbot</div>
    <div class='app-subtitle'>Contextual Retrieval · Vector Semantics & Embeddings</div>
</div>
""",
    unsafe_allow_html=True,
)

# Initialise session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render chat history
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(
            f"""
        <div class='msg-user'>
            <div class='msg-label msg-label-user'>You</div>
            {msg["content"]}
        </div>
        """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
        <div class='msg-assistant'>
            <div class='msg-label msg-label-assistant'>Assistant</div>
            {msg["content"]}
        </div>
        """,
            unsafe_allow_html=True,
        )

        # Show source chunks
        if "sources" in msg and msg["sources"]:
            with st.expander(f"📄 Source chunks used ({len(msg['sources'])} slides)"):
                for src in msg["sources"]:
                    st.markdown(
                        f"""
                    <div class='source-chip'>Slide {src['chunk_id']}</div>
                    <div class='source-text'>{src['enriched_text'][:300]}...</div>
                    """,
                        unsafe_allow_html=True,
                    )
                    st.markdown("<br>", unsafe_allow_html=True)

# Chat input
if prompt := st.chat_input("Ask anything about Vector Semantics & Embeddings..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.markdown(
        f"""
    <div class='msg-user'>
        <div class='msg-label msg-label-user'>You</div>
        {prompt}
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Generate answer
    with st.spinner("Retrieving & generating..."):
        answer, retrieved = ask(prompt)

    # Add assistant message
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": retrieved}
    )

    st.markdown(
        f"""
    <div class='msg-assistant'>
        <div class='msg-label msg-label-assistant'>Assistant</div>
        {answer}
    </div>
    """,
        unsafe_allow_html=True,
    )

    # Show source chunks
    with st.expander(f"📄 Source chunks used ({len(retrieved)} slides)"):
        for src in retrieved:
            st.markdown(
                f"""
            <div class='source-chip'>Slide {src['chunk_id']}</div>
            <div class='source-text'>{src['enriched_text'][:1000]}...</div>
            """,
                unsafe_allow_html=True,
            )
            st.markdown("<br>", unsafe_allow_html=True)

    st.rerun()
