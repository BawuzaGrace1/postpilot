"""Agentic RAG (Hard task 1): per-user brand guidelines that the agent searches on demand."""
import logging
from pathlib import Path

from src.config import DATA_DIR

log = logging.getLogger(__name__)


class BrandKnowledge:
    def __init__(self, user: str):
        self.dir = DATA_DIR / "brand" / user
        self.dir.mkdir(parents=True, exist_ok=True)
        self._store = None

    def add_document(self, name: str, text: str) -> None:
        safe = "".join(c for c in Path(name).stem if c.isalnum() or c in "-_ ") or "doc"
        (self.dir / f"{safe}.txt").write_text(text, encoding="utf-8")
        self._store = None  # force rebuild

    def list_documents(self) -> list[str]:
        return sorted(p.name for p in self.dir.glob("*.txt"))

    def delete_document(self, name: str) -> None:
        (self.dir / name).unlink(missing_ok=True)
        self._store = None

    def _build(self):
        from langchain_core.documents import Document
        from langchain_core.vectorstores import InMemoryVectorStore
        from langchain_openai import OpenAIEmbeddings
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        docs = [Document(page_content=p.read_text(encoding="utf-8"), metadata={"source": p.name})
                for p in self.dir.glob("*.txt")]
        if not docs:
            return None
        chunks = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80).split_documents(docs)
        return InMemoryVectorStore.from_documents(chunks, OpenAIEmbeddings(model="openai/text-embedding-3-small", check_embedding_ctx_length=False))

    def search(self, query: str, k: int = 3) -> list[str]:
        if self._store is None:
            self._store = self._build()
        if self._store is None:
            return []
        return [f"[{d.metadata['source']}] {d.page_content}"
                for d in self._store.similarity_search(query, k=k)]
