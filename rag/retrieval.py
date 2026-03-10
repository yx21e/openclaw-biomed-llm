from rag.vector_store import LocalVectorStore


class BiomedicalRetriever:
    def __init__(self, store: LocalVectorStore | None = None) -> None:
        self.store = store or LocalVectorStore()

    def retrieve_context(self, query: str) -> str:
        docs = self.store.similarity_search(query, top_k=2)
        if not docs:
            return ""
        segments: list[str] = []
        for doc in docs:
            title = doc.get("title", "Untitled")
            abstract = doc.get("abstract", "")
            segments.append(f"Title: {title}\nAbstract: {abstract}")
        return "\n\n".join(segments)

