from __future__ import annotations

import importlib
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Tuple

REQUIRED_MODULES: Dict[str, str] = {
    "dotenv": "python-dotenv",
    "git": "GitPython",
    "langchain_core": "langchain",
    "langchain_openai": "langchain-openai",
    "langchain_chroma": "langchain-chroma",
    "langchain_huggingface": "langchain-huggingface",
    "langchain_text_splitters": "langchain-text-splitters",
    "chromadb": "chromadb",
    "sentence_transformers": "sentence-transformers",
    "openai": "openai",
}


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _in_virtual_environment() -> bool:
    base_prefix = getattr(sys, "base_prefix", sys.prefix)
    real_prefix = getattr(sys, "real_prefix", None)
    return bool(real_prefix) or sys.prefix != base_prefix


def _verify_required_packages() -> None:
    missing_packages = []

    for module_name, package_name in REQUIRED_MODULES.items():
        try:
            importlib.import_module(module_name)
        except ModuleNotFoundError:
            missing_packages.append(package_name)

    if not missing_packages:
        return

    unique_packages = sorted(set(missing_packages))
    pip_install_cmd = f'"{sys.executable}" -m pip install -r requirements.txt'

    if len(unique_packages) == 1:
        package = unique_packages[0]
        raise RuntimeError(
            f"Error: Missing Python package: {package}\n"
            f"Run:\n"
            f'"{sys.executable}" -m pip install {package}\n\n'
            f"Or install all project dependencies:\n"
            f"{pip_install_cmd}"
        )

    packages_csv = ", ".join(unique_packages)
    raise RuntimeError(
        "Error: Missing required Python packages: "
        f"{packages_csv}\n"
        "Run:\n"
        f"{pip_install_cmd}"
    )


def _load_dotenv_file() -> None:
    dotenv_module = importlib.import_module("dotenv")
    load_dotenv = getattr(dotenv_module, "load_dotenv")
    load_dotenv()


def _verify_openai_key() -> str:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini").strip() or "gpt-4o-mini"

    if not api_key:
        raise RuntimeError(
            "Error: OPENAI_API_KEY is missing.\n"
            "Add it to your .env file:\n"
            "OPENAI_API_KEY=your_key_here"
        )

    return model_name


def _verify_git_executable() -> None:
    git_path = shutil.which("git")
    if not git_path:
        raise RuntimeError(
            "Error: Git is not installed on your machine.\n"
            "Install Git from:\n"
            "https://git-scm.com/downloads"
        )

    try:
        result = subprocess.run(
            ["git", "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise RuntimeError(
            "Error: Git is installed but not usable from this terminal.\n"
            "Ensure Git is added to PATH, then restart terminal."
        ) from exc

    if result.returncode != 0:
        raise RuntimeError(
            "Error: Git is installed but not working correctly in this terminal.\n"
            "Run `git --version` manually and fix PATH or reinstall Git."
        )


def _verify_pip_for_current_interpreter() -> None:
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pip", "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        raise RuntimeError(
            "Error: Could not run pip with the current Python interpreter.\n"
            "Use this command to reinstall pip:\n"
            f'"{sys.executable}" -m ensurepip --upgrade'
        ) from exc

    if result.returncode != 0:
        raise RuntimeError(
            "Error: pip is not available for the current Python interpreter.\n"
            "Run:\n"
            f'"{sys.executable}" -m ensurepip --upgrade\n'
            f'"{sys.executable}" -m pip install -r requirements.txt'
        )


def _print_environment_hints() -> None:
    print(f"Python executable: {sys.executable}")
    print(f"Python version: {sys.version.split()[0]}")

    if not _in_virtual_environment():
        print(
            "Warning: Virtual environment is not active.\n"
            "Recommended:\n"
            "1) python -m venv .venv\n"
            "2) .\\.venv\\Scripts\\activate\n"
            "3) python -m pip install -r requirements.txt"
        )


def validate_startup() -> str:
    _verify_pip_for_current_interpreter()
    _verify_required_packages()
    _load_dotenv_file()
    _verify_git_executable()
    model_name = _verify_openai_key()
    _print_environment_hints()
    return model_name


def _load_runtime_components() -> Tuple[type, type, type, type]:
    try:
        from chunker import RepositoryChunker
        from rag_engine import RepositoryRAGEngine
        from repo_loader import RepoLoader
        from vector_store import VectorStoreManager
    except ModuleNotFoundError as exc:
        missing_module = exc.name or "unknown module"
        raise RuntimeError(
            "Error: A required runtime module could not be imported: "
            f"{missing_module}\n"
            "Run:\n"
            f'"{sys.executable}" -m pip install -r requirements.txt'
        ) from exc

    return RepoLoader, RepositoryChunker, VectorStoreManager, RepositoryRAGEngine


def run() -> None:
    configure_logging()
    logger = logging.getLogger("main")

    try:
        model_name = validate_startup()
        RepoLoader, RepositoryChunker, VectorStoreManager, RepositoryRAGEngine = (
            _load_runtime_components()
        )
    except RuntimeError as exc:
        print(exc)
        sys.exit(1)

    repo_url = input("Paste GitHub repository URL:\n").strip()
    if not repo_url:
        print("Error: repository URL cannot be empty.")
        sys.exit(1)

    loader = RepoLoader()
    chunker = RepositoryChunker(chunk_size=1000, chunk_overlap=150)
    vector_manager = VectorStoreManager(
        embedding_model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    try:
        with tempfile.TemporaryDirectory(prefix="github_repo_explainer_") as tmp_dir:
            repo_path = Path(tmp_dir) / "repo"

            logger.info("Cloning repository...")
            loader.clone_repository(repo_url, repo_path)

            logger.info("Loading repository files...")
            files = loader.load_repository_files(repo_path)
            if not files:
                raise RuntimeError("No supported text/source files were found in this repository.")

            logger.info("Chunking files...")
            documents = chunker.create_documents(files)
            if not documents:
                raise RuntimeError("No chunks were created from repository files.")

            logger.info("Building in-memory vector store...")
            vector_store = vector_manager.create_store(documents)
            retriever = vector_manager.create_retriever(vector_store, k=6)

            rag_engine = RepositoryRAGEngine(retriever=retriever, model_name=model_name)

            print("=" * 50)
            print("GitHub Repository Explainer Ready")
            print("Repository indexed successfully")
            print("Ask questions about the repository")
            print("Type 'exit' to quit")
            print("=" * 50)

            while True:
                user_question = input("\nYou:\n").strip()
                if user_question.lower() == "exit":
                    print("Goodbye.")
                    break

                if not user_question:
                    continue

                try:
                    response = rag_engine.answer_question(user_question)
                    print(f"\nAssistant:\n\n{response.answer_text}")
                except Exception as exc:  # pragma: no cover - runtime guard
                    logger.exception("Failed to answer question")
                    print(f"Error while generating answer: {exc}")

    except Exception as exc:
        logger.exception("Application error")
        print(f"Error: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    run()
