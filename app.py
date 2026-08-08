"""
app.py
------
Streamlit UI for the RAG assistant.

Run with:
    streamlit run app.py

Make sure you've run `python ingest.py` first, and that GROQ_API_KEY
is set (see .env.example).
"""

import streamlit as st
from dotenv import load_dotenv

from rag_chain import ask_question

load_dotenv()

st.set_page_config(page_title="RAG Document Assistant", page_icon="📄")
st.title("📄 RAG Document Assistant")
st.caption(
    "Ask questions about the documents in `data/`. "
    "Every answer shows its sources and a confidence indicator."
)

if "history" not in st.session_state:
    st.session_state.history = []

question = st.chat_input("Ask a question about your documents...")

for turn in st.session_state.history:
    with st.chat_message("user"):
        st.write(turn["question"])
    with st.chat_message("assistant"):
        st.write(turn["answer"])
        if turn["sources"]:
            with st.expander("📚 Sources"):
                for s in turn["sources"]:
                    st.markdown(
                        f"**{s.filename}** (page {s.page}) — distance: `{s.distance}`"
                    )
                    st.caption(s.snippet)

if question:
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            result = ask_question(question)

        if not result.confident:
            st.warning(result.answer)
        else:
            st.write(result.answer)

        if result.sources:
            with st.expander("📚 Sources"):
                for s in result.sources:
                    st.markdown(
                        f"**{s.filename}** (page {s.page}) — distance: `{s.distance}`"
                    )
                    st.caption(s.snippet)

    st.session_state.history.append(
        {
            "question": question,
            "answer": result.answer,
            "sources": result.sources,
        }
    )
