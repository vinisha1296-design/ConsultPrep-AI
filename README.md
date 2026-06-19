# ConsultPrep AI

ConsultPrep AI is a Retrieval-Augmented Generation (RAG) application designed for consulting case interview preparation.

## Features

* Upload consulting casebooks and interview prep PDFs
* Semantic search using FAISS vector database
* HuggingFace sentence-transformer embeddings
* Gemini 2.5 Flash powered responses
* Cross-document analysis
* Interviewer mode
* Framework generation mode
* Source-grounded answers with citations

## Tech Stack

* Python
* Streamlit
* LangChain
* FAISS
* HuggingFace Embeddings
* Google Gemini API

## Architecture

PDF Upload
→ Text Chunking
→ Embeddings
→ FAISS Vector Store
→ MMR Retrieval
→ Gemini 2.5 Flash
→ Source-Cited Response

## Example Queries

* Compare profitability frameworks across consulting casebooks.
* Generate a market-entry framework.
* Run a profitability case interview.
* Compare M&A frameworks across documents.
