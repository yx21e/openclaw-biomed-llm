import json
import os

import gradio as gr
import requests

from api.extractor import BiomedicalExtractor


API_URL = os.getenv("EXTRACT_API_URL", "").strip()
_local_extractor: BiomedicalExtractor | None = None


def _extract_local(text: str) -> dict:
    global _local_extractor
    if _local_extractor is None:
        _local_extractor = BiomedicalExtractor()
    return _local_extractor.extract(text)


def run_extraction(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return json.dumps({"error": "input text is empty"}, indent=2)

    if API_URL:
        resp = requests.post(API_URL, json={"text": text}, timeout=30)
        resp.raise_for_status()
        return json.dumps(resp.json(), indent=2)

    result = _extract_local(text)
    return json.dumps(result, indent=2)


demo = gr.Interface(
    fn=run_extraction,
    inputs=gr.Textbox(
        label="Biomedical Text",
        lines=4,
        placeholder="APOE4 is strongly associated with Alzheimer's disease risk.",
    ),
    outputs=gr.Code(label="Extracted JSON", language="json"),
    title="OpenClaw Biomedical Relation Extractor",
    description="Extract gene-disease relationships using a transformer-powered pipeline.",
    allow_flagging="never",
)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)

