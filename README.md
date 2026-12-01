# gcheck

[Open the live checker](https://gcheck-jeshwanth.sounddragonfly512.chatgpt.site)

Paste a support answer or choose one of three examples. gcheck breaks it into factual claims and shows which ones the studio handbook supports, with a policy quote for each supported verdict.

## How scoring works

1. Groq runs Qwen 3.8 27B with reasoning disabled. The model reads the full policy, extracts the claims and checks each one. The full-policy score is the percentage of claims it marks supported.
2. With **Include RAG** enabled, MiniLM ranks handbook paragraphs by similarity to the answer. Groq checks the same claims again using only the three closest paragraphs. The report shows the retrieved passages, supported-claim counts and both sets of verdicts. Each claim also shows the percentage of enabled checks that supported it.
3. The final percentage is the mean of the two scores. Turn off **Include RAG** to use only the full-policy score. A score of 25% or less is **bad**, above 25% and below 75% is **average**, and 75% or higher is **good**. An answer with no factual claims has no grade.

A relevant passage can fall outside the top three. This can lower the combined grade even when the full policy supports the claim. With more time, I would compare answer-level retrieval with retrieving passages separately for each claim.

## Run locally

Install uv, copy `.env.example` to `.env`, and add a Groq API key. Run the mixed example with one command:

```sh
uv run python gcheck.py --files examples/policy.txt examples/average.txt
```

Use `--no-rag` to skip retrieval. Omit `--files` to pass two text strings directly. The first retrieval run downloads the quantized all-MiniLM-L6-v2 model. The Python CLI calls Groq through LangChain. The hosted JavaScript worker calls the same Groq model with prompts and schemas generated from the Python checker. The key stays on the server.

## Check the examples

`uv run python -m unittest -v` checks the full-policy examples against live Groq, the two grading boundaries, empty input and the two-pass comparison. These are the expected full-policy results:

| Sample | Supported claims | Score |
| --- | ---: | ---: |
| Bad | 1 of 4 | 25% |
| Average | 2 of 4 | 50% |
| Good | 3 of 4 | 75% |

## Web app

`uv run python web/build.py` bundles the handbook, the sample answers, their normalized passage vectors and the web worker. Start the local preview with `node --env-file=.env web/preview.mjs` (Node 22+), then open the URL it prints.

For a custom answer with RAG enabled, the browser downloads MiniLM on first use, embeds the answer, and sends its three highest-ranked passage IDs with the answer to the server. Example selections have their passage IDs precomputed using the same model. Each model verdict and support quote is generated at check time.
