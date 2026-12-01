"""Bundle only public assets and shared model instructions into the hosted worker."""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gcheck import INSTRUCTIONS, RAG_INSTRUCTIONS, Judgments, Report
from retrieval import MODEL, REVISION, passages, embed


def strict_schema(schema):
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            schema["additionalProperties"] = False
        for value in schema.values():
            strict_schema(value)
    return schema


def build():
    web = ROOT / "web"
    out = ROOT / "dist"
    (out / "server").mkdir(parents=True, exist_ok=True)
    (out / ".openai").mkdir(exist_ok=True)
    policy = (ROOT / "examples/policy.txt").read_text().strip()
    chunks = passages(policy)
    data = dict(policy=policy, passages=chunks, vectors=[embed(p).tolist() for p in chunks],
                examples=[(ROOT / f"examples/{name}.txt").read_text().strip()
                          for name in ("bad", "average", "good")],
                model=MODEL, revision=REVISION)
    data["examplePassages"] = []
    for answer in data["examples"]:
        query = embed(answer)
        top = sorted(range(len(chunks)), key=lambda i: float(query @ data["vectors"][i]), reverse=True)[:3]
        data["examplePassages"].append(top)
    assets = {name: (web / name).read_text() for name in ["index.html", "style.css", "app.js"]}
    config = dict(data=data, assets=assets, fullPrompt=INSTRUCTIONS, ragPrompt=RAG_INSTRUCTIONS,
                  fullSchema=strict_schema(Report.model_json_schema()),
                  ragSchema=strict_schema(Judgments.model_json_schema()))
    source = "const config = " + json.dumps(config, ensure_ascii=False) + ";\n"
    (out / "server/index.js").write_text(source + (web / "worker.mjs").read_text())
    shutil.copyfile(ROOT / ".openai/hosting.json", out / ".openai/hosting.json")


if __name__ == "__main__":
    build()
