"""Semantic search over intact policy paragraphs using the MiniLM encoder from learn."""
import re
from functools import lru_cache

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

MODEL = "Xenova/all-MiniLM-L6-v2"
REVISION = "751bff37182d3f1213fa05d7196b954e230abad9"


def passages(reference):
    blocks = re.split(r"\n\s*\n", reference.strip())
    # Short section headings carry no policy facts by themselves.
    sections = [block.strip() for block in blocks if len(block.split()) > 8 or re.search(r"[.!?]", block)]
    return sections or [reference.strip()]


@lru_cache(maxsize=1)
def encoder():
    def fetch(name):
        return hf_hub_download(MODEL, name, revision=REVISION)

    tokenizer = Tokenizer.from_file(fetch("tokenizer.json"))
    tokenizer.enable_truncation(max_length=256)
    session = ort.InferenceSession(fetch("onnx/model_quantized.onnx"), providers=["CPUExecutionProvider"])
    return tokenizer, session


def embed(text):
    tokenizer, session = encoder()
    tokens = tokenizer.encode(text)
    inputs = {"input_ids": [tokens.ids], "attention_mask": [tokens.attention_mask],
              "token_type_ids": [tokens.type_ids]}
    inputs = {field.name: np.asarray(inputs[field.name], dtype=np.int64) for field in session.get_inputs()}
    vector = session.run(None, inputs)[0][0].mean(axis=0)
    return vector / np.linalg.norm(vector)


def retrieve(reference, answer):
    query = embed(answer)
    return sorted(passages(reference), key=lambda passage: float(embed(passage) @ query), reverse=True)[:3]
