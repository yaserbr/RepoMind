from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List
from urllib.parse import urlparse

try:
    from git import GitCommandError, Repo
    from git.exc import GitCommandNotFound
except ModuleNotFoundError:
    GitCommandError = Exception  # type: ignore[assignment]
    GitCommandNotFound = Exception  # type: ignore[assignment]
    Repo = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)


@dataclass
class LoadedFile:
    """Represents a text file loaded from a repository."""

    relative_path: str
    language: str
    content: str


class RepoLoader:
    """Clone and load supported source files from a public GitHub repository."""

    INCLUDE_EXTENSIONS = {
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".java",
        ".cpp",
        ".c",
        ".cs",
        ".go",
        ".rs",
        ".php",
        ".html",
        ".css",
        ".json",
        ".yml",
        ".yaml",
        ".md",
        ".txt",
    }

    INCLUDE_FILENAMES = {
        "README.md",
        "package.json",
        "requirements.txt",
    }

    IGNORE_DIRS = {
        "node_modules",
        "dist",
        "build",
        "coverage",
        ".git",
        "venv",
        "__pycache__",
        ".next",
        ".gradle",
        "bin",
        "obj",
    }

    IGNORE_BINARY_EXTENSIONS = {
        ".exe",
        ".zip",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".mp4",
        ".mov",
        ".pdf",
        ".db",
        ".sqlite",
    }

    LANGUAGE_BY_EXTENSION = {
        ".py": "python",
        ".js": "javascript",
        ".ts": "typescript",
        ".tsx": "typescript-react",
        ".jsx": "javascript-react",
        ".java": "java",
        ".cpp": "cpp",
        ".c": "c",
        ".cs": "csharp",
        ".go": "go",
        ".rs": "rust",
        ".php": "php",
        ".html": "html",
        ".css": "css",
        ".json": "json",
        ".yml": "yaml",
        ".yaml": "yaml",
        ".md": "markdown",
        ".txt": "text",
    }

    def __init__(self, max_file_size_bytes: int = 1_500_000) -> None:
        self.max_file_size_bytes = max_file_size_bytes

    def clone_repository(self, repo_url: str, destination_path: Path) -> Path:
        """Clone a public GitHub repository into destination_path."""
        if Repo is None:
            raise RuntimeError(
                "Missing dependency: GitPython.\n"
                "Please run:\n"
                "python -m pip install -r requirements.txt"
            )

        self._validate_github_url(repo_url)
        logger.info("Cloning repository: %s", repo_url)

        try:
            Repo.clone_from(repo_url, str(destination_path))
        except GitCommandNotFound as exc:
            raise RuntimeError(
                "Git executable was not found.\n"
                "Install Git from:\n"
                "https://git-scm.com/downloads"
            ) from exc
        except GitCommandError as exc:
            raise RuntimeError(f"Failed to clone repository: {exc}") from exc

        logger.info("Repository cloned to: %s", destination_path)
        return destination_path

    def load_repository_files(self, repo_path: Path) -> List[LoadedFile]:
        """Load supported files recursively from repo_path."""
        loaded_files: List[LoadedFile] = []

        for root, dirs, files in os.walk(repo_path):
            dirs[:] = [d for d in dirs if d not in self.IGNORE_DIRS]

            for file_name in files:
                file_path = Path(root) / file_name

                if not self._should_include_file(file_path):
                    continue

                if file_path.suffix.lower() in self.IGNORE_BINARY_EXTENSIONS:
                    continue

                if file_path.stat().st_size > self.max_file_size_bytes:
                    logger.debug("Skipping large file: %s", file_path)
                    continue

                content = self._read_text_file(file_path)
                if not content.strip():
                    continue

                relative_path = file_path.relative_to(repo_path).as_posix()
                language = self._detect_language(file_path)

                loaded_files.append(
                    LoadedFile(
                        relative_path=relative_path,
                        language=language,
                        content=content,
                    )
                )

        logger.info("Loaded %d files from repository", len(loaded_files))
        return loaded_files

    def _should_include_file(self, file_path: Path) -> bool:
        file_name = file_path.name
        suffix = file_path.suffix.lower()

        if file_name in self.INCLUDE_FILENAMES:
            return True

        return suffix in self.INCLUDE_EXTENSIONS

    def _detect_language(self, file_path: Path) -> str:
        if file_path.name == "package.json":
            return "json"
        if file_path.name == "requirements.txt":
            return "text"

        return self.LANGUAGE_BY_EXTENSION.get(file_path.suffix.lower(), "text")

    def _read_text_file(self, file_path: Path) -> str:
        encodings = ("utf-8", "utf-8-sig", "latin-1")
        for encoding in encodings:
            try:
                return file_path.read_text(encoding=encoding)
            except UnicodeDecodeError:
                continue
            except OSError as exc:
                logger.warning("Could not read file %s: %s", file_path, exc)
                return ""
        return ""

    @staticmethod
    def _validate_github_url(repo_url: str) -> None:
        parsed = urlparse(repo_url)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError("Repository URL must start with http:// or https://")

        if parsed.netloc.lower() != "github.com":
            raise ValueError("Only github.com repository URLs are supported")

        path_parts = [part for part in parsed.path.split("/") if part]
        if len(path_parts) < 2:
            raise ValueError(
                "Repository URL must be in the format https://github.com/<owner>/<repo>"
            )
