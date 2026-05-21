from __future__ import annotations

import ast
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from repo_loader import LoadedFile

logger = logging.getLogger(__name__)


@dataclass
class ChunkSpan:
    start_line: int
    end_line: int
    chunk_type: str
    symbol_name: str


class RepositoryChunker:
    """Create intelligent chunks from repository files."""

    CODE_EXTENSIONS = {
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
    }

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )

        self.code_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\nclass ", "\ndef ", "\nfunction ", "\n\n", "\n", " ", ""],
        )

    def create_documents(self, files: List[LoadedFile]) -> List[Document]:
        """Convert repository files into LangChain documents."""
        all_documents: List[Document] = []

        for file in files:
            all_documents.extend(self._chunk_single_file(file))

        logger.info("Created %d chunks", len(all_documents))
        return all_documents

    def _chunk_single_file(self, file: LoadedFile) -> List[Document]:
        suffix = Path(file.relative_path).suffix.lower()

        if suffix == ".py":
            return self._chunk_python_file(file)

        if suffix in self.CODE_EXTENSIONS:
            return self._chunk_generic_code_file(file)

        return self._chunk_text_file(file)

    def _chunk_python_file(self, file: LoadedFile) -> List[Document]:
        try:
            spans = self._extract_python_spans(file.content)
        except SyntaxError:
            logger.debug("AST parsing failed for %s; using generic chunking", file.relative_path)
            return self._chunk_generic_code_file(file)

        if not spans:
            return self._chunk_generic_code_file(file)

        lines = file.content.splitlines()
        documents: List[Document] = []

        for span in spans:
            content = self._slice_lines(lines, span.start_line, span.end_line)
            if not content.strip():
                continue

            metadata = {
                "file_path": file.relative_path,
                "language": file.language,
                "chunk_type": span.chunk_type,
                "symbol_name": span.symbol_name,
            }
            documents.extend(self._split_large_chunk(content, metadata, code_like=True))

        # Add uncovered sections as logical sections.
        documents.extend(self._add_uncovered_sections(lines, spans, file))
        return documents

    def _chunk_generic_code_file(self, file: LoadedFile) -> List[Document]:
        lines = file.content.splitlines()
        boundaries = self._find_code_boundaries(lines)

        if not boundaries:
            return self._split_large_chunk(
                file.content,
                {
                    "file_path": file.relative_path,
                    "language": file.language,
                    "chunk_type": "section",
                    "symbol_name": "file_section",
                },
                code_like=True,
            )

        boundaries = sorted(set(boundaries))
        boundaries.append(len(lines) + 1)

        documents: List[Document] = []
        for idx in range(len(boundaries) - 1):
            start_line = boundaries[idx]
            end_line = boundaries[idx + 1] - 1
            if end_line < start_line:
                continue

            section = self._slice_lines(lines, start_line, end_line)
            if not section.strip():
                continue

            first_line = lines[start_line - 1] if start_line - 1 < len(lines) else ""
            chunk_type = self._classify_declaration(first_line)

            metadata = {
                "file_path": file.relative_path,
                "language": file.language,
                "chunk_type": chunk_type,
                "symbol_name": first_line.strip()[:120],
            }
            documents.extend(self._split_large_chunk(section, metadata, code_like=True))

        return documents

    def _chunk_text_file(self, file: LoadedFile) -> List[Document]:
        metadata = {
            "file_path": file.relative_path,
            "language": file.language,
            "chunk_type": "text_section",
            "symbol_name": "text_section",
        }
        return self._split_large_chunk(file.content, metadata, code_like=False)

    def _extract_python_spans(self, content: str) -> List[ChunkSpan]:
        tree = ast.parse(content)
        lines = content.splitlines()

        class Visitor(ast.NodeVisitor):
            def __init__(self) -> None:
                self.class_stack: List[str] = []
                self.spans: List[ChunkSpan] = []

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                method_lines = [
                    child.lineno
                    for child in node.body
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                class_end = getattr(node, "end_lineno", node.lineno)

                if method_lines:
                    class_end = max(node.lineno, min(method_lines) - 1)

                if class_end >= node.lineno:
                    self.spans.append(
                        ChunkSpan(
                            start_line=node.lineno,
                            end_line=class_end,
                            chunk_type="class",
                            symbol_name=node.name,
                        )
                    )

                self.class_stack.append(node.name)
                self.generic_visit(node)
                self.class_stack.pop()

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self._add_function_span(node)
                self.generic_visit(node)

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
                self._add_function_span(node)
                self.generic_visit(node)

            def _add_function_span(self, node: ast.AST) -> None:
                start = getattr(node, "lineno", None)
                end = getattr(node, "end_lineno", None)
                name = getattr(node, "name", "anonymous")

                if not start or not end:
                    return

                if self.class_stack:
                    class_name = self.class_stack[-1]
                    symbol = f"{class_name}.{name}"
                    chunk_type = "method"
                else:
                    symbol = str(name)
                    chunk_type = "function"

                self.spans.append(
                    ChunkSpan(
                        start_line=start,
                        end_line=end,
                        chunk_type=chunk_type,
                        symbol_name=symbol,
                    )
                )

        visitor = Visitor()
        visitor.visit(tree)

        # Remove invalid or empty spans and deduplicate.
        unique: Dict[str, ChunkSpan] = {}
        for span in visitor.spans:
            start = max(1, span.start_line)
            end = min(len(lines), span.end_line)
            if end < start:
                continue

            cleaned = ChunkSpan(
                start_line=start,
                end_line=end,
                chunk_type=span.chunk_type,
                symbol_name=span.symbol_name,
            )
            key = f"{cleaned.start_line}:{cleaned.end_line}:{cleaned.chunk_type}:{cleaned.symbol_name}"
            unique[key] = cleaned

        spans = sorted(unique.values(), key=lambda s: (s.start_line, s.end_line))
        return spans

    def _add_uncovered_sections(
        self,
        lines: List[str],
        spans: List[ChunkSpan],
        file: LoadedFile,
    ) -> List[Document]:
        if not lines:
            return []

        covered = [False] * len(lines)
        for span in spans:
            for i in range(span.start_line - 1, min(span.end_line, len(lines))):
                covered[i] = True

        documents: List[Document] = []
        start = None

        for idx, is_covered in enumerate(covered, start=1):
            if not is_covered and start is None:
                start = idx
            if is_covered and start is not None:
                documents.extend(self._build_section_document(lines, start, idx - 1, file))
                start = None

        if start is not None:
            documents.extend(self._build_section_document(lines, start, len(lines), file))

        return documents

    def _build_section_document(
        self,
        lines: List[str],
        start_line: int,
        end_line: int,
        file: LoadedFile,
    ) -> List[Document]:
        section = self._slice_lines(lines, start_line, end_line)
        if not section.strip():
            return []

        metadata = {
            "file_path": file.relative_path,
            "language": file.language,
            "chunk_type": "section",
            "symbol_name": f"section_{start_line}_{end_line}",
        }
        return self._split_large_chunk(section, metadata, code_like=True)

    def _split_large_chunk(
        self,
        content: str,
        metadata: Dict[str, str],
        code_like: bool,
    ) -> List[Document]:
        splitter = self.code_splitter if code_like else self.text_splitter
        parts = splitter.split_text(content)
        documents: List[Document] = []

        for index, part in enumerate(parts):
            cleaned = part.strip()
            if not cleaned:
                continue

            part_metadata = dict(metadata)
            part_metadata["sub_chunk_index"] = index
            documents.append(Document(page_content=cleaned, metadata=part_metadata))

        return documents

    @staticmethod
    def _slice_lines(lines: List[str], start_line: int, end_line: int) -> str:
        start = max(1, start_line)
        end = min(len(lines), end_line)
        if end < start:
            return ""
        return "\n".join(lines[start - 1 : end])

    def _find_code_boundaries(self, lines: List[str]) -> List[int]:
        boundaries: List[int] = [1]

        for idx, line in enumerate(lines, start=1):
            if self._looks_like_declaration(line):
                boundaries.append(idx)

        return sorted(set(boundaries))

    def _looks_like_declaration(self, line: str) -> bool:
        stripped = line.strip()
        if not stripped:
            return False

        patterns = (
            r"^(export\s+)?(default\s+)?class\s+\w+",
            r"^(async\s+)?def\s+\w+\s*\(",
            r"^(export\s+)?(async\s+)?function\s+\w+\s*\(",
            r"^(const|let|var)\s+\w+\s*=\s*(async\s*)?\([^)]*\)\s*=>",
            r"^(public|private|protected|static|final|async|override|virtual|sealed|internal|\s)+\w[\w<>,\[\]\s\*:&]*\s+\w+\s*\([^;]*\)\s*\{?",
            r"^\w[\w<>,\[\]\s\*:&]*\s+\w+\s*\([^;]*\)\s*\{?",
        )

        return any(re.match(pattern, stripped) for pattern in patterns)

    def _classify_declaration(self, line: str) -> str:
        stripped = line.strip()

        if "class " in stripped:
            return "class"

        if stripped.startswith(("def ", "async def ", "function ")):
            return "function"

        if "=>" in stripped or "(" in stripped:
            return "method"

        return "section"
