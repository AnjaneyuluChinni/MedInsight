# Medical RAG Chatbot

A Streamlit-based web application that lets you upload a medical PDF report, generate a plain-language summary, and ask natural-language questions about its contents — all powered by Google Gemini and a local FAISS vector store.

---

## Features

- **PDF Upload** — Upload any medical report in PDF format.
- **AI Summary** — One-click summary focusing on patient condition, diagnosis, abnormal results, and prescribed medicines.
- **RAG Q&A** — Ask questions about the report; answers are grounded strictly in the uploaded document.
- **Semantic Search** — Chunks are embedded with `all-MiniLM-L6-v2` and indexed in FAISS for fast nearest-neighbour retrieval.
- **Re-ranking** — Retrieved chunks are re-scored using keyword overlap and diagnosis-term bonuses before being sent to the LLM.
- **Diagnosis Extraction** — Regex-based extractor surfaces primary/secondary diagnoses directly from report text when a diagnosis question is detected.

---

## Tech Stack

| Layer | Library |
|---|---|
| UI | [Streamlit](https://streamlit.io/) |
| LLM | [Google Gemini](https://ai.google.dev/) (`gemini-2.5-flash` by default) |
| Embeddings | [sentence-transformers](https://www.sbert.net/) (`all-MiniLM-L6-v2`) |
| Vector Store | [FAISS](https://github.com/facebookresearch/faiss) |
| PDF Parsing | [pypdf](https://pypdf.readthedocs.io/) |
| Text Splitting | [LangChain](https://python.langchain.com/) `RecursiveCharacterTextSplitter` |

---

## Project Structure

```
medical-rag-chatbot/
├── app.py              # Streamlit UI — file upload, summary, Q&A
├── rag_pipeline.py     # Answer generation with Gemini + diagnosis extraction
├── summarizer.py       # Report summarization with Gemini
├── vector_store.py     # FAISS index build, search, and re-ranking
├── embeddings.py       # Sentence-transformer embedding helper
├── prompts.py          # LLM prompt templates
├── requirements.txt    # Python dependencies
├── .env                # API keys (not committed)
└── data/
    └── sample_reports/ # Sample PDF reports for testing
```

---

## Prerequisites

- Python 3.9+
- A [Google AI Studio](https://aistudio.google.com/) API key with access to Gemini

---

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/your-username/medical-rag-chatbot.git
cd medical-rag-chatbot
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_google_gemini_api_key_here
# Optional: override the default model
GEMINI_MODEL=gemini-2.5-flash
```

---

## Running the App

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501` in your browser.

---

## Usage

1. Click **Browse files** and upload a medical PDF report.
2. Click **Generate Summary** to get a plain-language overview of the report.
3. Type a question in the text box (e.g., *"What is the diagnosis?"*, *"What medications were prescribed?"*) and press Enter.
4. The chatbot retrieves the most relevant sections from the report and answers using only that content.

---

## How It Works

```
PDF Upload
    │
    ▼
Text Extraction (pypdf)
    │
    ▼
Chunking (RecursiveCharacterTextSplitter — 500 chars, 100 overlap)
    │
    ▼
Embedding (all-MiniLM-L6-v2)  ──►  FAISS Index
                                         │
                                    User Question
                                         │
                                    Query Embedding
                                         │
                                    ANN Search (top-k × 3 candidates)
                                         │
                                    Re-ranking (semantic + keyword + diagnosis bonus)
                                         │
                                    Top-k Chunks
                                         │
                                    Gemini LLM (RAG_PROMPT)
                                         │
                                    Answer displayed in UI
```

---

## Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | — | **Required.** Your Google Gemini API key. |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model name to use. |

---

## Dependencies

```
streamlit
langchain
langchain-community
langchain-text-splitters
google-generativeai
sentence-transformers
faiss-cpu
pypdf
python-dotenv
```

Install all at once with `pip install -r requirements.txt`.

---

## Disclaimer

This tool is intended for **informational and research purposes only**. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare provider for medical decisions.

---

## License

This project is licensed under the [MIT License](LICENSE).
