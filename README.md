# YouTube Video Chatbot using LangChain RAG

## Overview

A local Retrieval-Augmented Generation (RAG) project that lets users ask questions about a YouTube video using its transcript as the knowledge source. The project focuses on the LangChain RAG pipeline: transcript ingestion, text chunking, embedding generation, FAISS vector search, prompt construction, and grounded answer generation with an Ollama-hosted LLM.

Streamlit is used only as the interface layer. The core learning value of this project is the LangChain pipeline implemented in `rag_pipeline.py`.

When the user asks a question, LangChain retrieves the most relevant transcript chunks and sends them to a local chat model with a prompt that instructs the model to answer only from the provided context.

## Features

* Accepts YouTube video URLs from `youtube.com`

* Extracts English transcripts using `youtube-transcript-api`

* Uses `RecursiveCharacterTextSplitter` for transcript chunking

* Generates embeddings locally with Ollama and `nomic-embed-text`

* Stores transcript embeddings in an in-memory FAISS vector store

* Uses LangChain retrievers for semantic similarity search

* Builds a LangChain runnable chain with `RunnableParallel`, `RunnablePassthrough`, and `RunnableLambda`

* Generates grounded answers using `ChatOllama` with `qwen2.5:7b-instruct-q4_K_M`

* Parses model output with `StrOutputParser`

* Provides a simple Streamlit chat interface for interacting with the video

## Tech Stack

| Layer             | Technology                       |
| ----------------- | -------------------------------- |
| Language          | Python 3.11                      |
| RAG Framework     | LangChain                        |
| LLM Runtime       | Ollama                           |
| Chat Model        | `qwen2.5:7b-instruct-q4_K_M`     |
| Embedding Model   | `nomic-embed-text`               |
| Vector Store      | FAISS                            |
| Text Splitting    | `RecursiveCharacterTextSplitter` |
| Transcript Source | `youtube-transcript-api`         |
| UI                | Streamlit                        |
| Output Parsing    | `StrOutputParser`                |

## Project Structure

```text
YoutubeChatbot/
├── app.py              # Streamlit interface and session flow
├── rag_pipeline.py     # LangChain RAG pipeline
├── util.py             # YouTube video ID extraction helper
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

## Architecture

The application has two main layers:

1. Interface layer: `app.py`

   * Validates the YouTube URL

   * Sends the URL to the RAG pipeline

   * Stores basic chat state in Streamlit session state

   * Displays the conversation

2. LangChain RAG layer: `rag_pipeline.py`

   * Extracts the transcript

   * Splits transcript text into chunks

   * Creates embeddings

   * Builds a FAISS vector store

   * Creates a retriever

   * Builds the LangChain chain

   * Generates answers from retrieved context

     <br />

## Installation

### System setup

Install Python 3.11:

```powershell
winget install Python.Python.3.11
```

Install Ollama:

```powershell
irm https://ollama.com/install.ps1 | iex
```

Download the required LLM and embedding models:

```powershell
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama pull nomic-embed-text:latest
```

### Project setup

Open the project in VS Code, then open the terminal in the project folder.

Create a Python 3.11 virtual environment:

```powershell
py -3.11 -m venv myenv
```

Activate the environment:

```powershell
myenv\Scripts\activate
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again:

```powershell
myenv\Scripts\activate
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

## Usage

Start the app:

```powershell
streamlit run app.py
```

Then:

1. Paste a YouTube URL.
2. Click **Submit Video**.
3. Wait for the transcript to be fetched, chunked, embedded, and indexed.
4. Ask questions about the video.

Example questions:

* What is the main topic of this video?

* Summarize the key ideas.

* What examples does the speaker explain?

* What are the most important takeaways?

* Does the video mention any tools, libraries, or frameworks?

## Learning Outcomes

This project demonstrates how to:

* Build a complete RAG pipeline with LangChain

* Use YouTube transcripts as an external knowledge source

* Convert raw transcript text into LangChain documents

* Split long text into retrieval-friendly chunks

* Generate local embeddings with Ollama

* Store and search vectors with FAISS

* Convert a vector store into a LangChain retriever

* Compose a runnable chain using LangChain Expression Language

* Use `PromptTemplate` to constrain answer generation

* Connect retrieved context to a local LLM

* Build a lightweight user interface around an LLM pipeline

## Current Limitations

* The app depends on videos having an available English transcript.

* The FAISS index is stored in memory and is lost when the app restarts.

* Only one active video is supported at a time in the current app flow.

* Retrieval uses a fixed top-k value of `2`.

* There are no citations or timestamps in generated answers yet.

* The local answer quality depends on the installed Ollama model.
