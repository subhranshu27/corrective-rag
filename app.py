DB_DIR = "faiss_db"

from eval import evaluate_rag

import hashlib
import shutil
import io
import os

import streamlit as st
import numpy as np
import pymupdf

from PIL import Image
from rapidocr_onnxruntime import RapidOCR

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document

from crag import (
    State,
    doc_eval,
    query_rewrite,
    web_search,
    refine,
    generate,
    route_after_eval,
)

from langgraph.graph import StateGraph, START, END


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Corrective RAG | AI Document Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown(
    """
    <style>
    @import url(
      'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap'
    );

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .stApp {
        background: #0b1020;
        color: #e8edf8;
    }

    [data-testid="stHeader"] {
        background: rgba(11, 16, 32, 0.9);
    }

    [data-testid="stSidebar"] {
        background: #101729;
        border-right: 1px solid #263149;
    }

    [data-testid="stSidebar"] > div {
        padding-top: 2rem;
    }

    .hero {
        padding: 28px 30px;
        border: 1px solid #293753;
        border-radius: 22px;
        background: linear-gradient(
            125deg, #172647 0%, #111a30 55%, #17233b 100%
        );
        margin-bottom: 24px;
    }

    .eyebrow {
        color: #83aaff;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
    }

    .hero h1 {
        font-size: clamp(28px, 4vw, 42px);
        line-height: 1.2;
        margin: 12px 0;
        color: #f3f6ff;
        font-weight: 800;
    }

    .hero p {
        color: #aab8d2;
        font-size: 15px;
        line-height: 1.8;
        margin-bottom: 0;
    }

    .section-title {
        color: #f1f5ff;
        font-size: 19px;
        font-weight: 700;
        margin: 18px 0 12px 0;
    }

    .info-card {
        background: #131d32;
        border: 1px solid #293650;
        border-radius: 16px;
        padding: 18px;
        margin: 8px 0 14px 0;
    }

    .info-label {
        color: #91a3c1;
        font-size: 12px;
        margin-bottom: 8px;
    }

    .info-value {
        color: #eef3ff;
        font-size: 16px;
        font-weight: 700;
        overflow-wrap: anywhere;
    }

    .answer-card {
        background: #121c30;
        border: 1px solid #2b3a58;
        border-left: 4px solid #7da5ff;
        border-radius: 15px;
        padding: 24px;
        margin-top: 10px;
        line-height: 1.9;
    }

    .answer-label {
        color: #8eb0ff;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1.4px;
        margin-bottom: 14px;
    }

    .step-chip {
        display: inline-block;
        background: #1c2943;
        border: 1px solid #334768;
        color: #b6ccff;
        border-radius: 20px;
        padding: 6px 11px;
        font-size: 11px;
        margin: 3px 3px 3px 0;
    }

    .muted {
        color: #94a3bd;
        font-size: 13px;
        line-height: 1.7;
    }

    .stTextInput input,
    .stTextArea textarea {
        background: #111a2c !important;
        color: #f1f5ff !important;
        border: 1px solid #34435f !important;
        border-radius: 12px !important;
    }

    [data-testid="stFileUploader"] {
        background: #121c30;
        border: 1px dashed #51658b;
        border-radius: 15px;
        padding: 12px;
    }

    .stButton > button {
        background: linear-gradient(100deg, #547ff4, #7866e9);
        color: white;
        border: none;
        border-radius: 11px;
        padding: 12px 18px;
        min-height: 45px;
        font-weight: 700;
        transition: 0.2s ease;
    }

    .stButton > button:hover {
        border: 1px solid #a6baff;
        filter: brightness(1.12);
    }

    div[data-testid="stExpander"] {
        background: #111a2c;
        border: 1px solid #293650;
        border-radius: 12px;
    }

    hr {
        border-color: #293650;
    }

    footer {
        visibility: hidden;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# HEADER
# =========================================================

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">✦ AI-powered document intelligence</div>
        <h1>Corrective RAG Assistant</h1>
        <p>
            Ask questions about your PDFs. Retrieve relevant passages,
            evaluate document relevance, rewrite queries when necessary,
            and generate grounded answers using your CRAG pipeline.
        </p>
        <br>
        <span class="step-chip">PDF ingestion</span>
        <span class="step-chip">FAISS retrieval</span>
        <span class="step-chip">Relevance evaluation</span>
        <span class="step-chip">Query rewriting</span>
        <span class="step-chip">Answer generation</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("## 📚 CRAG Studio")
    st.caption("Your personal document intelligence workspace")

    st.divider()

    st.markdown("### ⚙️ System configuration")

    st.markdown(
        """
        <div class="info-card">
            <div class="info-label">Vector database</div>
            <div class="info-value">FAISS</div>
        </div>
        <div class="info-card">
            <div class="info-label">Embedding model</div>
            <div class="info-value">MiniLM-L6-v2</div>
        </div>
        <div class="info-card">
            <div class="info-label">PDF OCR engine</div>
            <div class="info-value">RapidOCR</div>
        </div>
        <div class="info-card">
            <div class="info-label">Orchestration</div>
            <div class="info-value">LangGraph CRAG</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown("### 🔄 Retrieval pipeline")
    st.markdown(
        """
        <span class="step-chip">1. Retrieve</span>
        <span class="step-chip">2. Evaluate</span>
        <span class="step-chip">3. Rewrite if needed</span>
        <span class="step-chip">4. Refine context</span>
        <span class="step-chip">5. Generate</span>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    if st.button("🗑️ Clear current session", use_container_width=True):
        for key in ("file_id", "vs", "history", "last_result"):
            st.session_state.pop(key, None)

        st.rerun()

    st.markdown(
        '<p class="muted">Local document retrieval · '
        'Your configured CRAG nodes handle generation and web search.</p>',
        unsafe_allow_html=True,
    )


# =========================================================
# EMBEDDINGS AND OCR
# =========================================================

@st.cache_resource
def get_embedding():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
    )


@st.cache_resource
def get_ocr_engine():
    return RapidOCR()


embedding = get_embedding()
ocr_engine = get_ocr_engine()


# =========================================================
# CUSTOM PDF LOADER
# =========================================================

def load_pdf(pdf_bytes):
    docs = []

    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
        for i, page in enumerate(pdf):
            text = page.get_text().strip()

            # OCR pages that contain little or no extractable text
            if len(text) < 20:
                pix = page.get_pixmap(dpi=200)

                img = np.array(
                    Image.open(io.BytesIO(pix.tobytes("png")))
                )

                result, _ = ocr_engine(img)

                text = (
                    "\n".join(item[1] for item in result)
                    if result
                    else ""
                )

            docs.append(
                Document(
                    page_content=text,
                    metadata={"page": i + 1},
                )
            )

    return docs


# =========================================================
# RETRIEVAL NODE
# =========================================================

def make_retrieve_node(retriever):
    def retrieve_node(state: State):
        docs = retriever.invoke(state["question"])
        return {"docs": docs}

    return retrieve_node


# =========================================================
# GRAPH CONSTRUCTION
# =========================================================

def build_crag_graph(vector_store):
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 4}
    )

    graph = StateGraph(State)

    graph.add_node("retrieve", make_retrieve_node(retriever))
    graph.add_node("eval_each_doc", doc_eval)
    graph.add_node("rewrite_query", query_rewrite)
    graph.add_node("web_search", web_search)
    graph.add_node("refine", refine)
    graph.add_node("generate", generate)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "eval_each_doc")

    graph.add_conditional_edges(
        "eval_each_doc",
        route_after_eval,
        {
            "refine": "refine",
            "rewrite_query": "rewrite_query",
        },
    )

    graph.add_edge("rewrite_query", "web_search")
    graph.add_edge("web_search", "refine")
    graph.add_edge("refine", "generate")
    graph.add_edge("generate", END)

    return graph.compile()


# =========================================================
# MAIN WORKSPACE
# =========================================================

left, right = st.columns([1.4, 1], gap="large")

with left:
    st.markdown(
        '<div class="section-title">📄 Upload your knowledge source</div>',
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Choose a PDF document",
        type=["pdf"],
        help="Upload a text-based or scanned PDF.",
        label_visibility="collapsed",
    )

with right:
    st.markdown(
        '<div class="section-title">🧠 How it works</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="info-card">
            <div class="info-value">Retrieve → Evaluate → Refine</div>
            <p class="muted">
                Your query enters the LangGraph workflow. Relevant
                documents are refined directly; otherwise, the graph
                rewrites the query and invokes your web-search node.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================
# PDF PROCESSING
# =========================================================

if uploaded:
    file_bytes = uploaded.getvalue()
    file_id = hashlib.md5(file_bytes).hexdigest()

    if st.session_state.get("file_id") != file_id:
        with st.status(
            "Preparing your document...",
            expanded=True,
        ) as status:
            try:
                st.write("Reading PDF pages and extracting text...")
                docs = load_pdf(file_bytes)

                chunks = RecursiveCharacterTextSplitter(
                    chunk_size=900,
                    chunk_overlap=150,
                ).split_documents(docs)

                for chunk in chunks:
                    chunk.page_content = (
                        chunk.page_content
                        .encode("utf-8", "ignore")
                        .decode("utf-8", "ignore")
                    )

                if not any(
                    chunk.page_content.strip()
                    for chunk in chunks
                ):
                    raise ValueError(
                        "No readable text was extracted from this PDF."
                    )

                st.write(
                    f"Creating embeddings for {len(chunks)} chunks..."
                )

                vector_store = FAISS.from_documents(
                    chunks,
                    embedding,
                )

                st.write("Saving the FAISS index...")
                vector_store.save_local(DB_DIR)

                st.session_state["file_id"] = file_id
                st.session_state["vs"] = vector_store
                st.session_state["history"] = []
                st.session_state.pop("last_result", None)

                status.update(
                    label="Document ready!",
                    state="complete",
                    expanded=False,
                )

            except Exception as exc:
                status.update(
                    label="Document processing failed",
                    state="error",
                )
                st.error(f"Could not process this PDF: {exc}")
                st.stop()

    st.markdown("---")

    # Document status
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-label">DOCUMENT</div>
                <div class="info-value">📄 {uploaded.name}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-label">FILE SIZE</div>
                <div class="info-value">{len(file_bytes) / (1024 * 1024):.2f} MB</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            """
            <div class="info-card">
                <div class="info-label">INDEX STATUS</div>
                <div class="info-value">🟢 Ready</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Build graph only when needed
    if (
        "app_graph" not in st.session_state
        or st.session_state.get("graph_file_id") != file_id
    ):
        st.session_state["app_graph"] = build_crag_graph(
            st.session_state["vs"]
        )
        st.session_state["graph_file_id"] = file_id

    app = st.session_state["app_graph"]

    # =====================================================
    # QUESTION INPUT
    # =====================================================

    st.markdown(
        '<div class="section-title">💬 Ask your document</div>',
        unsafe_allow_html=True,
    )

    with st.form("question_form", clear_on_submit=False):
        query = st.text_input(
            "Your question",
            placeholder="e.g. What are the main findings in this document?",
        )

        submitted = st.form_submit_button(
            "✨ Generate answer",
            use_container_width=True,
        )

    if submitted:
        if not query.strip():
            st.warning("Please enter a question first.")

        else:
            initial_state = {
                "question": query.strip(),
                "docs": [],
                "good_docs": [],
                "verdict": "",
                "reason": "",
                "strips": [],
                "kept_strips": [],
                "refined_context": "",
                "web_query": "",
                "web_docs": [],
                "answer": "",
            }

            try:
                with st.spinner(
                    "Running retrieval, relevance evaluation, and generation..."
                ):
                    result = app.invoke(initial_state)

                    # ==========================================
                    # DEEPEVAL EVALUATION
                    # ==========================================
                    with st.spinner("Evaluating answer quality..."):
                        try:
                            evaluation_results = evaluate_rag(
                                question=query.strip(),
                                answer=result.get("answer", ""),
                                context=result.get("refined_context", ""),
                            )
                            result["evaluation"] = evaluation_results

                        except Exception as exc:
                            result["evaluation"] = {}
                            st.warning(f"Evaluation failed: {exc}")

                st.session_state["last_result"] = result
                st.session_state["last_query"] = query.strip()

                history = st.session_state.setdefault("history", [])
                history.append(
                    {
                        "question": query.strip(),
                        "answer": result.get("answer", ""),
                    }
                )

            except Exception as exc:
                st.error(f"CRAG pipeline failed: {exc}")

    # =====================================================
    # ANSWER DISPLAY
    # =====================================================

    result = st.session_state.get("last_result")

    if result:
        st.markdown("---")

        st.markdown(
            '<div class="section-title">✦ Generated response</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-label">YOUR QUESTION</div>
                <div class="info-value">
                    {st.session_state.get("last_query", "")}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        answer = result.get("answer", "")

        with st.container(border=True):
            st.markdown(
                '<div class="answer-label">AI RESPONSE</div>',
                unsafe_allow_html=True,
            )

            if answer:
                st.markdown(answer)
            else:
                st.info("The graph did not return an answer.")

            if answer:
                st.download_button(
                    "⬇️ Download answer",
                    data=answer,
                    file_name="crag_answer.txt",
                    mime="text/plain",
                )

        # ==========================================
        # DEEPEVAL EVALUATION DASHBOARD
        # ==========================================

        evaluation = result.get("evaluation", {})

        if evaluation:
            st.markdown("---")

            st.markdown(
                '<div class="section-title">'
                '📊 RAG Quality Evaluation Dashboard'
                '</div>',
                unsafe_allow_html=True,
            )

            # Extract scores
            metric_names = {
                "FaithfulnessMetric": "Faithfulness",
                "AnswerRelevancyMetric": "Answer Relevancy",
                "ContextualRelevancyMetric": "Contextual Relevancy",
            }

            scores = {
                metric_names.get(name, name): data["score"]
                for name, data in evaluation.items()
            }

            average_score = (
                sum(scores.values()) / len(scores)
                if scores else 0
            )

            passed_count = sum(
                1 for data in evaluation.values()
                if data["passed"]
            )

            # Overall summary
            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Average Metric Score",
                    f"{average_score * 100:.1f}%",
                )

            with col2:
                st.metric(
                    "Metrics Passed",
                    f"{passed_count}/{len(evaluation)}",
                )

            with col3:
                st.metric(
                    "Metrics Evaluated",
                    len(evaluation),
                )

            st.markdown("### Individual Metric Performance")

            # Individual metric cards
            cols = st.columns(len(evaluation))

            for col, (name, data) in zip(
                cols, evaluation.items()
            ):
                display_name = metric_names.get(name, name)
                score = data["score"]

                with col:
                    st.markdown(f"#### {display_name}")

                    st.metric(
                        label="Score",
                        value=f"{score * 100:.1f}%",
                    )

                    st.progress(
                        max(0.0, min(1.0, score))
                    )

                    if data["passed"]:
                        st.success("PASS")
                    else:
                        st.error("FAIL")

            # Detailed explanations
            st.markdown("### Evaluation Details")

            for name, data in evaluation.items():
                display_name = metric_names.get(name, name)

                with st.expander(
                    f"{display_name} — "
                    f"{data['score'] * 100:.1f}%"
                ):
                    st.write("**Evaluation reason:**")

                    st.write(
                        data.get("reason")
                        or "No explanation returned."
                    )

                    st.write(
                        "**Threshold:** 70%"
                    )

                    st.write(
                        "**Status:**",
                        "Passed" if data["passed"] else "Failed",
                    )

            st.caption(
                "Evaluation performed using DeepEval "
                "with a Groq LLM judge."
            )

        # =================================================
        # SOURCE CONTEXT: WEB RESULTS OR PDF RETRIEVAL
        # =================================================

        web_docs = result.get("web_docs") or []
        web_query = result.get("web_query") or ""

        # If the CRAG web-search node populated web_docs or web_query,
        # display web context. Otherwise, show the retrieved PDF chunks.
        used_web_search = bool(web_docs or web_query)

        if used_web_search:
            st.markdown(
                '<div class="section-title">🌐 Web context</div>',
                unsafe_allow_html=True,
            )

            if web_query:
                st.caption(f"Web search query: {web_query}")

            if web_docs:
                st.caption(
                    f"{len(web_docs)} web result(s) returned by the CRAG graph."
                )

                for index, item in enumerate(web_docs, start=1):
                    # Support both LangChain Document objects and dictionaries.
                    if isinstance(item, dict):
                        metadata = item.get("metadata", {}) or {}
                        content = (
                            item.get("page_content")
                            or item.get("content")
                            or item.get("snippet")
                            or item.get("description")
                            or ""
                        )
                        title = (
                            item.get("title")
                            or metadata.get("title")
                            or f"Web result {index}"
                        )
                        url = (
                            item.get("url")
                            or item.get("link")
                            or metadata.get("url")
                            or metadata.get("source")
                            or ""
                        )
                    else:
                        metadata = getattr(item, "metadata", {}) or {}
                        content = getattr(item, "page_content", str(item))
                        title = (
                            metadata.get("title")
                            or metadata.get("name")
                            or f"Web result {index}"
                        )
                        url = (
                            metadata.get("url")
                            or metadata.get("link")
                            or metadata.get("source")
                            or ""
                        )

                    with st.expander(f"🌐 {title}"):
                        if url:
                            st.markdown(f"**Source:** [{url}]({url})")
                        if content:
                            st.markdown(str(content))
                        if metadata:
                            st.caption(f"Metadata: {metadata}")
            else:
                st.info(
                    "The graph entered the web-search path, but no web documents "
                    "were returned. Check the web_search node in crag.py."
                )

        else:
            source_docs = (
                result.get("good_docs")
                or result.get("docs")
                or []
            )

            st.markdown(
                '<div class="section-title">🔎 Retrieved context</div>',
                unsafe_allow_html=True,
            )

            if source_docs:
                st.caption(
                    f"{len(source_docs)} source document(s) retrieved from your PDF."
                )

                for index, doc in enumerate(source_docs, start=1):
                    metadata = getattr(doc, "metadata", {}) or {}
                    page = metadata.get("page", "Unknown")

                    with st.expander(f"📄 Source {index} · Page {page}"):
                        st.markdown(getattr(doc, "page_content", str(doc)))
                        st.caption(f"Metadata: {metadata}")
            else:
                st.caption(
                    "No source documents were returned in the displayed state fields. "
                    "Check your CRAG nodes if sources are stored under different keys."
                )

    # =====================================================
    # QUERY HISTORY
    # =====================================================

    history = st.session_state.get("history", [])

    history.append({
    "question": query.strip(),
    "answer": result.get("answer", ""),
    "evaluation": result.get("evaluation", {})
})

    if len(history) > 1:
        st.markdown("---")
        st.markdown(
            '<div class="section-title">🕘 Recent questions</div>',
            unsafe_allow_html=True,
        )

        for index, item in enumerate(reversed(history[:-1]), start=1):
            with st.expander(item["question"]):
                st.markdown(item["answer"] or "No answer returned.")

else:
    # Empty state
    st.markdown(
        """
        <div class="info-card" style="text-align:center;padding:42px 20px;">
            <div style="font-size:46px;">📚</div>
            <h3 style="color:#edf2ff;">Your knowledge workspace starts here</h3>
            <p class="muted">
                Upload a PDF above to create a searchable knowledge base.
                Then ask questions and let the corrective retrieval pipeline
                improve the context before generating a response.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")
st.markdown(
    """
    <p class="muted" style="text-align:center;">
        CRAG Studio · Powered by Streamlit, LangGraph, FAISS and Hugging Face
    </p>
    """,
    unsafe_allow_html=True,
)
