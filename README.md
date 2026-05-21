# GitHub Repository Explainer

A terminal-based Retrieval-Augmented Generation (RAG) assistant that explains **public GitHub repositories**.

The application:
1. Prompts for a public GitHub repository URL.
2. Clones it into a temporary directory.
3. Loads relevant source/document files.
4. Chunks code intelligently (functions/classes/methods/sections).
5. Creates embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
6. Builds an **in-memory** Chroma vector index (no persistence).
7. Runs an interactive terminal Q&A loop.

## Constraints Implemented

- Terminal only (no frontend, no Streamlit/Gradio)
- GitHub URL input only
- No local project path input
- No vector DB persistence
- No repository caching between runs
- Grounded responses only from retrieved repository chunks

## Project Structure

```text
github_repo_explainer/
??? main.py
??? rag_engine.py
??? repo_loader.py
??? chunker.py
??? vector_store.py
??? requirements.txt
??? .env.example
??? README.md
```

## Setup (Windows)

### 1. Create virtual environment

```powershell
python -m venv .venv
```

### 2. Activate virtual environment

```powershell
.\.venv\Scripts\activate
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

```powershell
copy .env.example .env
```

Edit `.env`:

```env
OPENAI_API_KEY=your_openai_api_key
MODEL_NAME=gpt-4o-mini
```

## Run

```powershell
python main.py
```

Example prompt flow:

```text
Paste GitHub repository URL:
https://github.com/fastapi/fastapi
```

## Example Questions

- Explain project architecture.
- Explain startup sequence.
- Where is authentication handled?
- Where are API routes defined?
- Where is database connection implemented?
- What libraries are used?
- Explain package.json.
- Identify potential security risks.

## Startup Validation

At startup, the app validates:
- Required Python packages
- `.env` loading support (`python-dotenv`)
- `OPENAI_API_KEY`
- Git executable availability
- Python/pip interpreter context

If something is missing, it exits with actionable instructions instead of a traceback.

## Troubleshooting (Windows)

### 1) `ModuleNotFoundError: No module named 'git'`

Cause: `GitPython` is not installed in the same interpreter used to run `main.py`.

Fix:

```powershell
python -m pip install GitPython
python -m pip install -r requirements.txt
```

Verify in the same terminal:

```powershell
python -c "import git; print(git.__version__)"
```

### 2) Virtual environment not activated

Fix:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
python -m pip install -r requirements.txt
```

### 3) Reinstall dependencies cleanly

```powershell
python -m pip uninstall -y GitPython langchain langchain-openai langchain-chroma langchain-huggingface langchain-text-splitters chromadb sentence-transformers openai python-dotenv
python -m pip install -r requirements.txt
```

### 4) Check Python interpreter path

Ensure the same interpreter is used for install and run:

```powershell
where python
python -c "import sys; print(sys.executable)"
python -m pip --version
```

If `python -m pip --version` points to a different environment, activate the correct venv and reinstall.

### 5) Git is not installed / not on PATH

Check:

```powershell
git --version
```

If command fails, install Git:

- https://git-scm.com/downloads

After installation, restart terminal and run again.

## Notes

- Large repositories may take longer to clone and index.
- The first run may download embedding model files.
- If answer context is missing, the assistant responds with:
  - `I could not find this information in the repository.`
