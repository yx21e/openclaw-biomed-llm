import json
import os
import re
from dataclasses import dataclass
from typing import Dict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL_ID = os.getenv("BIOMED_MODEL_ID", "distilgpt2")
MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "120"))


@dataclass
class ExtractedRelation:
    gene: str
    disease: str
    relation: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "gene": self.gene,
            "disease": self.disease,
            "relation": self.relation,
        }


class BiomedicalExtractor:
    def __init__(self, model_id: str = DEFAULT_MODEL_ID) -> None:
        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = None
        self.model = None
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id)
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            self.model = AutoModelForCausalLM.from_pretrained(model_id).to(self.device)
            self.model.eval()
        except Exception:
            # Keep service available in restricted/offline environments.
            self.tokenizer = None
            self.model = None

    def extract(self, text: str) -> Dict[str, str]:
        if self.model is None or self.tokenizer is None:
            return self._rule_fallback(text)
        prompt = self._build_prompt(text)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        generated = self.tokenizer.decode(output[0], skip_special_tokens=True)
        model_segment = generated[len(prompt) :].strip() if generated.startswith(prompt) else generated
        parsed = self._parse_json(model_segment)
        if parsed:
            return parsed
        return self._rule_fallback(text)

    @staticmethod
    def _build_prompt(text: str) -> str:
        return (
            "You are a biomedical information extraction system.\n"
            "Extract one primary gene-disease relation from the text.\n"
            "Return JSON only with keys: gene, disease, relation.\n\n"
            f"Text: {text}\n"
            "JSON:"
        )

    @staticmethod
    def _parse_json(generated: str) -> Dict[str, str] | None:
        match = re.search(r"\{.*?\}", generated, flags=re.DOTALL)
        if not match:
            return None
        raw = match.group(0).strip()
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            return None
        required = ("gene", "disease", "relation")
        if all(k in obj and isinstance(obj[k], str) for k in required):
            return {k: obj[k].strip() for k in required}
        return None

    @staticmethod
    def _rule_fallback(text: str) -> Dict[str, str]:
        # Conservative regex fallback to keep endpoint reliable when model output is malformed.
        gene_match = re.search(r"\b([A-Z0-9-]{3,})\b", text)
        disease_match = re.search(r"with ([A-Za-z' -]+?)(?: risk|\.|,|$)", text, flags=re.IGNORECASE)
        relation = "association"
        if re.search(r"\brisk\b", text, flags=re.IGNORECASE):
            relation = "risk association"
        gene = gene_match.group(1).strip() if gene_match else "unknown"
        disease = disease_match.group(1).strip() if disease_match else "unknown"
        return ExtractedRelation(gene=gene, disease=disease, relation=relation).to_dict()
