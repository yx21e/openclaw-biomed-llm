from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from api.extractor import BiomedicalExtractor
from rag.retrieval import BiomedicalRetriever


app = FastAPI(
    title="OpenClaw Biomed LLM Extraction API",
    version="1.0.0",
    description="Extract structured biomedical relationships from research text.",
)

extractor = BiomedicalExtractor()
retriever = BiomedicalRetriever()


class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=3, description="Biomedical sentence or paragraph")
    use_retrieval: bool = Field(default=False, description="Enable RAG context placeholder")


class ExtractResponse(BaseModel):
    gene: str
    disease: str
    relation: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/extract", response_model=ExtractResponse)
def extract(request: ExtractRequest) -> ExtractResponse:
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Input text is empty")
    model_input = text
    if request.use_retrieval:
        context = retriever.retrieve_context(text)
        if context:
            model_input = f"Context:\n{context}\n\nQuery:\n{text}"
    result = extractor.extract(model_input)
    return ExtractResponse(**result)

