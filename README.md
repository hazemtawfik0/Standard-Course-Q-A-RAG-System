# 🎓 Standard Course Q&A RAG System

<p align="center">
  A local, course-grounded question-answering application built with
  <strong>Streamlit</strong>, <strong>FAISS</strong>,
  <strong>Sentence Transformers</strong>, and a local
  <strong>Qwen2.5</strong> language model.
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="FAISS" src="https://img.shields.io/badge/Vector_Search-FAISS-0467DF">
  <img alt="Local AI" src="https://img.shields.io/badge/AI-Local%20Inference-success">
  <img alt="Platform" src="https://img.shields.io/badge/Platform-Windows-lightgrey?logo=windows">
</p>

---

## Overview

**Standard Course Q&A RAG System** is a local Retrieval-Augmented Generation
application that answers questions using only the indexed course materials
included in the repository.

The system converts a user's question into an embedding, searches a
course-specific FAISS vector index, retrieves the most relevant passages, and
then produces a grounded answer using either:

- **Qwen2.5-1.5B-Instruct**, running locally; or
- a lightweight **extractive fallback**, suitable for lower-memory devices.

The application also displays the source locations and retrieved passages used
to produce each answer.

## Supported Courses

- Python Programming
- Computational Data Science
- Database Systems

## Key Features

- Course-specific semantic search
- Prebuilt FAISS vector indexes
- Local language-model inference
- Grounded answers based only on retrieved course content
- Automatic CPU or CUDA GPU detection
- Source references and similarity scores
- Expandable retrieved-passage view
- Extractive fallback when the local LLM is disabled or unavailable
- Streamlit chat interface
- Local execution with no external API key required
- One-click Windows setup and launch scripts

## How It Works

```mermaid
flowchart LR
    A[Student Question] --> B[Sentence Transformer]
    B --> C[Query Embedding]
    C --> D[Course-Specific FAISS Index]
    D --> E[Top Relevant Passages]
    E --> F{Local LLM Enabled?}
    F -->|Yes| G[Qwen2.5-1.5B-Instruct]
    F -->|No| H[Extractive Fallback]
    G --> I[Grounded Answer]
    H --> I
    I --> J[Answer + Sources + Retrieved Passages]
```

## Technology Stack

| Component | Technology |
|---|---|
| User interface | Streamlit |
| Vector search | FAISS |
| Embeddings | `sentence-transformers/multi-qa-MiniLM-L6-cos-v1` |
| Local generation | `Qwen/Qwen2.5-1.5B-Instruct` |
| Machine learning | PyTorch and Transformers |
| Data files | JSON and FAISS indexes |
| Primary language | Python |

## Project Structure

```text
Standard-Course-Q-A-RAG-System/
├── app.py
├── requirements.txt
├── 1_setup.bat
├── 2_run_app.bat
├── optional_download_models.bat
├── download_models.py
├── README_LOCAL_DEPLOYMENT.txt
├── q&a.ipynb
├── rag_config.json
├── run_summary.json
├── course_chunks.json
├── computational_data_science.faiss
├── computational_data_science_map.json
├── database_systems.faiss
├── database_systems_map.json
├── python_programming.faiss
├── python_programming_map.json
└── .gitignore
```

## Requirements

- Windows 10 or Windows 11 for the included `.bat` scripts
- 64-bit Python 3.11
- Internet connection during the initial package and model download
- Sufficient storage for Python packages and Hugging Face model files
- CUDA-compatible GPU is optional; CPU execution is supported

## Quick Start on Windows

### 1. Clone the repository

```powershell
git clone https://github.com/hazemtawfik0/Standard-Course-Q-A-RAG-System.git
cd Standard-Course-Q-A-RAG-System
```

### 2. Run the first-time setup

Double-click:

```text
1_setup.bat
```

The script will:

1. Check for Python 3.11.
2. Create a local `.venv` virtual environment.
3. Upgrade `pip`.
4. Install all packages from `requirements.txt`.

### 3. Start the application

Double-click:

```text
2_run_app.bat
```

The application will be available at:

```text
http://localhost:8501
```

Keep the command window open while using the app.

## Manual Installation

The application can also be started manually.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

> The included batch files are Windows-specific, but the Python application
> itself can be launched manually on other supported platforms.

## Optional: Download Models in Advance

The embedding and generation models are downloaded automatically when first
needed. To download them before launching the application, run:

```powershell
python download_models.py
```

On Windows, you may also double-click:

```text
optional_download_models.bat
```

After the models are cached locally, the application can reuse them without
downloading them again.

## Using the Application

1. Select a course from the sidebar.
2. Keep **Use Qwen2.5 local LLM** enabled for generated answers.
3. Disable the local LLM for a faster, lower-memory extractive answer.
4. Enter a question in the chat box.
5. Open **Sources** to inspect the source locations.
6. Open **Retrieved passages** to review the supporting context and scores.
7. Use **Clear chat** to reset the conversation.

## Retrieval Pipeline

The current application:

1. Cleans the user's question.
2. Generates a normalized query embedding.
3. Searches the selected course's FAISS index.
4. Retrieves up to three distinct relevant passages.
5. Rejects results below the minimum similarity threshold.
6. Generates a concise answer from the retrieved context.
7. Falls back to extractive sentence selection when needed.
8. Displays the answer together with its sources and retrieved passages.

## Configuration

General retrieval and indexing metadata is stored in:

```text
rag_config.json
```

Important runtime settings are also defined near the top of `app.py`, including:

```python
TOP_K = 3
CANDIDATE_K = 30
MIN_SCORE = 0.30
GENERATION_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
```

After changing the course collection or index files, ensure that the course
mapping in `app.py` and the index metadata in `rag_config.json` remain
consistent.

## Adding Another Course

Adding a new course requires more than adding a document. You must:

1. Extract and clean the source material.
2. Split it into chunks.
3. Generate embeddings with the same embedding model.
4. create a FAISS index and a corresponding map file.
5. Add the chunks to the course chunk collection.
6. Register the new course and file slug in the application configuration.
7. Test retrieval quality and similarity thresholds.

The included notebook can be used as a development reference for the indexing
workflow.

## Troubleshooting

### Python launcher was not found

Install 64-bit Python 3.11 and enable **Add Python to PATH** during
installation.

### The virtual environment does not exist

Run:

```text
1_setup.bat
```

before starting `2_run_app.bat`.

### A required FAISS or JSON file is missing

Keep `app.py`, `course_chunks.json`, `rag_config.json`, all `.faiss` files, and
all corresponding `_map.json` files in the same directory.

### The first question takes a long time

The first use may download and initialize the embedding and generation models.
Later runs use the locally cached model files.

### The computer runs out of memory

Disable **Use Qwen2.5 local LLM** in the sidebar. Semantic retrieval and the
grounded extractive fallback will continue to work.

### The answer is not found

The system is intentionally restricted to the selected course materials. Try:

- selecting the correct course;
- asking a more specific question;
- using terminology found in the course; or
- verifying that the information exists in the indexed material.

## Limitations

- The system is not a general-purpose chatbot.
- Answers are limited to the included indexed course materials.
- Retrieval quality depends on the source documents, chunking, and thresholds.
- The local language model may be slower on CPU-only computers.
- Updating source documents requires rebuilding the relevant vector indexes.
- Generated answers should still be reviewed when used for assessed academic work.

## Security and Privacy

- No API key is required.
- Questions are processed locally by the application.
- The project does not intentionally upload chat content to an external API.
- Hugging Face is contacted when model files need to be downloaded.

## Contributing

Contributions are welcome.

1. Fork the repository.
2. Create a feature branch:

   ```bash
   git checkout -b feature/your-feature-name
   ```

3. Commit your changes:

   ```bash
   git commit -m "Add your feature"
   ```

4. Push the branch:

   ```bash
   git push origin feature/your-feature-name
   ```

5. Open a pull request.

## Roadmap

Potential future improvements include:

- Additional courses and document collections
- Automated document ingestion and index rebuilding
- Configurable retrieval parameters in the interface
- Conversation-aware follow-up questions
- Answer evaluation and retrieval metrics
- Docker support
- Automated tests and continuous integration
- Public cloud deployment instructions

## License

No license file is currently included. Add a license before specifying
permissions for reuse, modification, or redistribution.

## Author

**Hazem Tawfik**

- GitHub: [@hazemtawfik0](https://github.com/hazemtawfik0)
- Repository: [Standard-Course-Q-A-RAG-System](https://github.com/hazemtawfik0/Standard-Course-Q-A-RAG-System)

---

<p align="center">
  Built for grounded, transparent, and locally operated course question answering.
</p>
