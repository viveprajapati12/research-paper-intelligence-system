# 🧠 Research Paper Intelligence System

An AI-powered system that helps you **search, understand, and compare research papers** using semantic search, keyword extraction, and an LLM-powered agent.

Built as part of a Coding Blocks project, this notebook demonstrates how to combine **embeddings**, **vector search**, **NLP keyword extraction**, and **LLM agents** into one intelligent research assistant.

---

## 📌 Features

- **Semantic Paper Search** — Search thousands of ML/AI research papers using natural language queries instead of exact keyword matching.
- **Keyword Extraction** — Automatically extract the most important keywords/keyphrases from any paper's abstract or text using KeyBERT.
- **Paper Comparison** — Compare two research papers side-by-side based on their abstracts, powered by an LLM.
- **Conversational Agent** — A LangChain-based agent that uses these capabilities as callable tools to answer research questions.

---

## 🗂️ Dataset

- **Dataset used:** [`CShorten/ML-ArXiv-Papers`](https://huggingface.co/datasets/CShorten/ML-ArXiv-Papers) (via Hugging Face `datasets`)
- Contains paper **titles** and **abstracts**, combined into a single `paper_text` field for embedding and search.
- A subset (15,000 papers) is used for this project.

---

## ⚙️ Tech Stack / Libraries

| Component | Library |
|---|---|
| Dataset loading | `datasets` (Hugging Face) |
| Data handling | `pandas`, `numpy` |
| Embeddings | `sentence-transformers` |
| Vector search | `faiss-cpu` |
| Keyword extraction | `KeyBERT` |
| LLM & agent framework | `langchain`, `langchain-community`, `langchain-core`, `langchain-huggingface` |
| LLM provider | `langchain-groq` (ChatGroq) |
| Similarity metrics | `scikit-learn` (cosine similarity) |

---

## 🔍 How It Works

1. **Load & Prepare Data** — Load the ML-ArXiv-Papers dataset and combine title + abstract into a single text field.
2. **Generate Embeddings** — Use a Sentence Transformer model to convert paper text into dense vector embeddings (cached locally as `paper_embeddings.npy`).
3. **Build FAISS Index** — Store embeddings in a FAISS index (`paper_faiss.index`) for fast similarity search.
4. **Keyword Extraction** — Use KeyBERT to extract top keyphrases from any given text.
5. **LLM Agent** — Wrap the search, keyword extraction, and comparison logic as LangChain `@tool` functions, then create an agent (powered by Groq LLM) that can call these tools to answer user questions.

### 🔧 Available Agent Tools
- `search_papers(query)` — Finds the most relevant papers for a query from the FAISS database.
- `extract_keywords(text, top_n)` — Extracts top keywords/keyphrases from a given text.
- `compare_papers(paper1, paper2)` — Finds the closest matching papers for two inputs and asks the LLM to compare them.

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Install dependencies
```bash
pip install datasets pandas numpy sentence-transformers faiss-cpu keybert
pip install langchain langchain-community langchain-core langchain-huggingface langchain-groq
```

### 3. Set up your Groq API key
This project uses **ChatGroq** as the LLM. You'll need a free API key from [Groq Console](https://console.groq.com/).

If running in Google Colab, store it using:
```python
from google.colab import userdata
GROQ_API_KEY = userdata.get('GROQ_API_KEY')
```
If running locally, set it as an environment variable instead:
```bash
export GROQ_API_KEY="your-api-key-here"
```

### 4. Run the notebook
Open `Coding_Blocks_Research_Paper_Intelligence_System.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab and run the cells in order.

---

## 📁 Project Structure
```
├── Coding_Blocks_Research_Paper_Intelligence_System.ipynb   # Main notebook
├── paper_embeddings.npy                                     # Cached embeddings (generated on first run)
├── paper_faiss.index                                        # Cached FAISS index (generated on first run)
└── README.md
```

---

## 📝 Notes
- Embeddings and the FAISS index are cached to disk so they don't need to be regenerated every run.
- This project was built as a learning/demo project (Coding Blocks) to showcase RAG-style (Retrieval-Augmented Generation) architecture combined with agentic tool-calling.

---

## 📄 License
This project is open-source. Feel free to use and modify it for learning purposes.
