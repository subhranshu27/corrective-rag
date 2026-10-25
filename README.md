🔍 Corrective RAG (CRAG) — Document Question Answering System

A document-based Corrective Retrieval-Augmented Generation (CRAG) application built with LangChain, LangGraph, FAISS, and Streamlit. The system retrieves relevant information from uploaded PDF documents, evaluates the relevance of retrieved chunks, and improves the retrieval process when the initial results are insufficient.

Unlike a basic RAG pipeline, this project introduces a corrective workflow that can rewrite queries and use web search to improve the quality of the context provided to the language model.

✨ Features

📄 PDF Upload: Upload PDF documents and ask questions about their content.

🔎 Semantic Search: Retrieve relevant document chunks using FAISS vector search.

🧠 Hugging Face Embeddings: Generate text embeddings locally using sentence-transformers/all-MiniLM-L6-v2.

⚖️ Document Relevance Evaluation: Evaluate retrieved documents to identify relevant context.

🔄 Query Rewriting: Reformulate questions when the original retrieval results are insufficient.

🌐 Web Search Fallback: Use Tavily search to obtain additional information when needed.

🛠️ Corrective Retrieval Workflow: Use LangGraph to coordinate retrieval, evaluation, query rewriting, web search, refinement, and answer generation.

👁️ OCR Support: Use RapidOCR to extract text from scanned or image-based PDF pages when applicable.

💬 Interactive Interface: Ask questions through a Streamlit web application.

⚡ Local Vector Storage: Store and retrieve document embeddings using FAISS.


🧰 Tech Stack

Technology

Purpose

Python

Core programming language

Streamlit

Interactive web interface

LangChain

LLM and retrieval integration

LangGraph

Workflow orchestration and conditional routing

FAISS

Vector storage and similarity search

Hugging Face

Local text embedding model

RapidOCR

OCR for scanned or image-based pages

PyMuPDF

PDF parsing and text extraction

Groq

Language model inference

Tavily

Web search for supplementary information

python-dotenv

Environment variable management
