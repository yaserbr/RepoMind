from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)

NOT_FOUND_MESSAGE = "I could not find this information in the repository."


@dataclass
class RAGResponse:
    answer_text: str
    source_files: List[str]
    retrieved_documents: List[Document]


class RepositoryRAGEngine:
    """Handle retrieval and grounded generation for repository Q&A."""

    def __init__(self, retriever, model_name: str = "gpt-4o-mini") -> None:
        self.retriever = retriever
        self.llm = ChatOpenAI(model=model_name, temperature=0)

        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """
You are GitHub Repository Explainer.
You must answer ONLY from the provided repository context.
Do not use outside knowledge.
Do not invent files, functions, APIs, architecture, or behavior.

If the answer is not clearly present in the context, respond EXACTLY with:
I could not find this information in the repository.

If the answer is present, respond with exactly this structure:
Explanation:
<grounded explanation>

Reasoning:
<why the retrieved code supports this answer>
""".strip(),
                ),
                (
                    "human",
                    """
Repository context:
{context}

User question:
{question}
""".strip(),
                ),
            ]
        )

    def answer_question(self, question: str) -> RAGResponse:
        """Retrieve relevant chunks and generate grounded answer."""
        docs = self.retriever.invoke(question)
        logger.info("Retrieved %d chunks for question", len(docs))

        if not docs:
            return RAGResponse(
                answer_text=f"{NOT_FOUND_MESSAGE}\n\nSources:\n- None",
                source_files=[],
                retrieved_documents=[],
            )

        context = self._format_context(docs)
        messages = self.prompt.format_messages(context=context, question=question)
        response = self.llm.invoke(messages)
        model_text = str(response.content).strip()

        source_files = self._unique_source_files(docs)

        if model_text.strip().startswith(NOT_FOUND_MESSAGE):
            answer = self._append_sources(NOT_FOUND_MESSAGE, source_files)
        else:
            answer = self._compose_grounded_answer(model_text, source_files)

        return RAGResponse(
            answer_text=answer,
            source_files=source_files,
            retrieved_documents=docs,
        )

    def _compose_grounded_answer(self, model_text: str, source_files: List[str]) -> str:
        cleaned = model_text.strip()

        if "Explanation:" not in cleaned:
            cleaned = f"Explanation:\n{cleaned}\n\nReasoning:\nDerived from retrieved repository chunks."

        files_block = "\n".join(f"- {path}" for path in source_files) if source_files else "- None"
        sources_block = (
            "\n".join(f"{idx}. {path}" for idx, path in enumerate(source_files, start=1))
            if source_files
            else "1. None"
        )

        return (
            f"{cleaned}\n\n"
            f"Relevant Files:\n{files_block}\n\n"
            f"Sources:\n{sources_block}"
        )

    def _append_sources(self, text: str, source_files: List[str]) -> str:
        sources_block = (
            "\n".join(f"{idx}. {path}" for idx, path in enumerate(source_files, start=1))
            if source_files
            else "1. None"
        )
        return f"{text}\n\nSources:\n{sources_block}"

    @staticmethod
    def _unique_source_files(docs: List[Document]) -> List[str]:
        seen = set()
        files: List[str] = []

        for doc in docs:
            file_path = doc.metadata.get("file_path", "unknown")
            if file_path not in seen:
                seen.add(file_path)
                files.append(file_path)

        return files

    @staticmethod
    def _format_context(docs: List[Document]) -> str:
        sections = []
        for idx, doc in enumerate(docs, start=1):
            file_path = doc.metadata.get("file_path", "unknown")
            language = doc.metadata.get("language", "unknown")
            chunk_type = doc.metadata.get("chunk_type", "section")
            symbol = doc.metadata.get("symbol_name", "")

            sections.append(
                (
                    f"[Chunk {idx}]\n"
                    f"file_path: {file_path}\n"
                    f"language: {language}\n"
                    f"chunk_type: {chunk_type}\n"
                    f"symbol_name: {symbol}\n"
                    "content:\n"
                    f"{doc.page_content}\n"
                )
            )

        return "\n".join(sections)
