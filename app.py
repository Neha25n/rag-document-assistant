"""
app.py
------
Streamlit UI for the RAG assistant.

Two ways to get content into the index, both from inside the app —
no terminal access needed:
1. Upload PDF/TXT files via the sidebar.
2. Paste raw text directly via the sidebar.

Run with:
    streamlit run app.py
"""

import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

import doc_check
import ingest
import rag_chain
from rag_chain import ask_question

load_dotenv()

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

st.set_page_config(
    page_title="Document Workspace",
    page_icon=":material/description:",
    layout="wide",
)
st.markdown(
    f"<style>{Path(__file__).with_name('workspace.css').read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True,
)

if "history" not in st.session_state:
    st.session_state.history = []
if "processed_files" not in st.session_state:
    # Tracks (filename, size) pairs already indexed this session, so a
    # Streamlit rerun doesn't re-embed the same upload over and over.
    st.session_state.processed_files = set()


def _render_health(h):
    """One-line parse/chunk quality summary for a document."""
    status = "Ready" if h["ok"] else "Needs review"
    st.markdown(f"**{h['filename']}** · {status} · {h['chunks']} chunks (avg {h['avg_len']} chars)")
    for issue in h["issues"]:
        st.caption(f"• {issue}")


def _render_sources(sources):
    label = "1 source" if len(sources) == 1 else f"{len(sources)} sources"
    with st.expander(label, icon=":material/description:"):
        for s in sources:
            page_label = f" (page {s.page})" if s.page is not None else ""
            st.markdown(f"**{s.filename}**{page_label} — similarity: `{s.similarity}`")
            st.caption(s.snippet)


# ---------------------------------------------------------------------------
# Sidebar: upload, paste, and manage documents
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="library-heading"><span class="document-mark" aria-hidden="true"></span>'
        '<h2>Document library</h2></div>',
        unsafe_allow_html=True,
    )

    uploaded_files = st.file_uploader(
        "Add files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        new_paths = []
        for uploaded in uploaded_files:
            file_key = (uploaded.name, uploaded.size)
            if file_key in st.session_state.processed_files:
                continue  # already indexed this session

            dest_path = DATA_DIR / uploaded.name
            dest_path.write_bytes(uploaded.getvalue())
            new_paths.append(dest_path)
            st.session_state.processed_files.add(file_key)

        if new_paths:
            with st.spinner(f"Indexing {len(new_paths)} file(s)..."):
                try:
                    n_chunks = ingest.ingest_files(new_paths, rebuild=False)
                    rag_chain.reset_vectorstore_cache()
                    st.success(f"Added {len(new_paths)} file(s) — {n_chunks} chunks indexed.")
                    st.session_state.last_health = [
                        doc_check.check_new_document(p) for p in new_paths
                    ]
                except Exception as e:
                    st.error(f"Failed to index file(s): {e}")

    with st.expander("Paste text", icon=":material/content_paste:"):
        pasted_name = st.text_input("Document name (optional)", key="paste_name")
        pasted_text = st.text_area("Document text", height=150, key="paste_text")
        if st.button("Add pasted text"):
            if pasted_text.strip():
                safe_name = "".join(
                    c for c in (pasted_name.strip() or "") if c.isalnum() or c in "-_ "
                ).strip()
                safe_name = safe_name or f"pasted-{int(time.time())}"
                dest_path = DATA_DIR / f"{safe_name}.txt"
                dest_path.write_text(pasted_text, encoding="utf-8")
                with st.spinner("Indexing pasted text..."):
                    try:
                        n_chunks = ingest.ingest_files([dest_path], rebuild=False)
                        rag_chain.reset_vectorstore_cache()
                        st.session_state.processed_files.add(
                            (dest_path.name, dest_path.stat().st_size)
                        )
                        st.success(f"Added '{dest_path.name}' — {n_chunks} chunks indexed.")
                        st.session_state.last_health = [doc_check.check_new_document(dest_path)]
                    except Exception as e:
                        st.error(f"Failed to index text: {e}")
            else:
                st.warning("Paste some text first.")

    # Automatic ingestion check: did parsing + chunking work on what was just added?
    if st.session_state.get("last_health"):
        with st.expander("Document health check", expanded=True):
            for h in st.session_state.last_health:
                _render_health(h)

    st.divider()

    existing_files = sorted(
        p.name for p in DATA_DIR.glob("*") if p.suffix.lower() in (".pdf", ".txt")
    )
    file_count = len(existing_files)
    st.markdown(
        f'<div class="files-heading"><h3>Library files</h3><span>{file_count}</span></div>',
        unsafe_allow_html=True,
    )
    if existing_files:
        with st.container(key="document-list"):
            for name in existing_files:
                st.text(name)
    else:
        st.caption("Your library is empty.")

    if existing_files and st.button("Run retrieval self-test", type="tertiary"):
        # LLM writes questions from random chunks; we check the right chunk comes back.
        with st.spinner("Generating test questions and checking retrieval..."):
            try:
                all_chunks = ingest.load_all_chunks()
                llm = rag_chain._load_llm()
                results = []
                for name in existing_files:
                    gen = doc_check.generate_questions(
                        doc_check.sample_chunks(all_chunks, name, 5),
                        lambda p: llm.invoke(p).content,
                    )
                    if gen:
                        results.append((name, doc_check.selftest(gen, rag_chain.retrieve)))
                st.session_state.selftest = results
            except Exception as e:
                st.error(f"Self-test failed: {e}")
    for name, res in st.session_state.get("selftest", []):
        st.caption(
            f"**{name}**: hit@{rag_chain.TOP_K} {res['hit_at_k']:.0%}, MRR {res['mrr']:.2f} "
            f"({res['n']} generated questions)"
        )

    if existing_files and st.button("Clear all documents", type="tertiary"):
        for p in DATA_DIR.glob("*"):
            if p.suffix.lower() in (".pdf", ".txt"):
                p.unlink()
        ingest.clear_vectorstore()
        rag_chain.reset_vectorstore_cache()
        st.session_state.processed_files = set()
        st.session_state.history = []
        st.session_state.last_health = []
        st.session_state.selftest = []
        st.rerun()

# ---------------------------------------------------------------------------
# Main chat area
# ---------------------------------------------------------------------------
has_documents = rag_chain.has_documents()

st.markdown(
    '<header class="workspace-header"><h1>Document workspace</h1>'
    '<p>Search across your files and review the passages behind each answer.</p></header>',
    unsafe_allow_html=True,
)

question = st.chat_input(
    "Ask about your documents" if has_documents else "Add documents to start asking questions",
    disabled=not has_documents,
)

if not st.session_state.history and not question:
    if has_documents:
        title = "Start with a question"
        description = "Ask a question about your documents."
    else:
        title = "Add a document to begin"
        description = "Upload a PDF or TXT file, or paste text in the document library."
    st.markdown(
        '<section class="workspace-empty">'
        '<span class="document-mark" aria-hidden="true"></span>'
        f'<h2>{title}</h2><p>{description}</p></section>',
        unsafe_allow_html=True,
    )

for turn in st.session_state.history:
    with st.chat_message("user", avatar=":material/person:"):
        st.write(turn["question"])
    with st.chat_message("assistant", avatar=":material/description:"):
        if turn.get("confident", True):
            st.write(turn["answer"])
        else:
            st.warning(turn["answer"])
        if turn["sources"]:
            _render_sources(turn["sources"])

if question:
    with st.chat_message("user", avatar=":material/person:"):
        st.write(question)

    with st.chat_message("assistant", avatar=":material/description:"):
        with st.spinner("Searching documents..."):
            result = ask_question(question)

        if not result.confident:
            st.warning(result.answer)
        else:
            st.write(result.answer)

        if result.sources:
            _render_sources(result.sources)

    st.session_state.history.append(
        {
            "question": question,
            "answer": result.answer,
            "sources": result.sources,
            "confident": result.confident,
        }
    )
