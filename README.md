# knowledge_agent

Cited answers from internal documents, with role filtering and abstention. Runs offline; no API key.

## Run (from this directory)

    uv sync
    uv run python -m knowledge_agent.ingest
    uv run python -m knowledge_agent.app "How many leave days can be carried forward?" --user-role manager
    uv run python -m knowledge_agent.eval
    uv run pytest

Without uv:

    python3 -m venv .venv && . .venv/bin/activate
    pip install -e . pytest
    python -m knowledge_agent.ingest

Optional extras: `uv sync --extra llm --extra ragas` (or `pip install -e ".[llm,ragas]"`).

## Answering

The default `extractive` backend is offline and quotes source lines. To compose answers with Claude,
set `ANTHROPIC_API_KEY` and pass `--llm anthropic` (or `KA_LLM=anthropic`); this **sends retrieved
chunks to the API**. `KA_LLM_MODEL` picks the model. Not yet run against the live API.

Every answer is verified: chunk IDs must be among those retrieved, quotes must be found in the chunk
(shown as the full source lines), and figures must appear in a verified quote. No valid citation
means abstention. This does **not** prove a real quote supports the sentence citing it.

## Evaluation

`tests/eval_dataset.json` holds direct, multi-hop and unanswerable cases. `eval.py` writes
`eval_report.md` and `.json`. Exit code 1 means a leak or unverified citation; `--strict` fails on any
failed case. `eval_heldout.json` is a second set (`--dataset`); its failures have now been read, so
write new cases before tuning further. ragas, if installed, adds non-LLM context recall; LLM-judged ragas metrics are not wired up.

## Layout

| File | Job |
|---|---|
| `ingest.py` | load, parse metadata, chunk by structure, sync the index |
| `store.py` | SQLite schema: documents, chunks, vectors |
| `embed.py` | offline hashed embeddings |
| `retrieve.py` | role filter, BM25 + vector, rank fusion |
| `rerank.py` | lexical reranker and optional cross-encoder |
| `generate.py` | response model, prompts, backends, citation verification |
| `app.py` / `eval.py` | CLI / evaluation harness |

## Retrieval

    from knowledge_agent.retrieve import retrieve
    retrieve("what does Sev 1 mean", user_role="employee", top_k=5)

Role filter, then BM25 and vector search over the allowed chunks, reciprocal rank fusion (k=60),
then reranking of the best 20. `rerank_score` orders results. `retrieval_score` only reflects rank
positions, so do not threshold on it. BM25 is built per query from allowed chunks, so restricted
text cannot shift scores.

| Variable | Values |
|---|---|
| `KA_RERANKER` | `auto` (default), `lexical`, `cross-encoder` |
| `KA_RERANKER_MODEL` | model name or local directory (default `cross-encoder/ms-marco-MiniLM-L-6-v2`) |

For the cross-encoder, `pip install sentence-transformers` and save the model locally first; it is
never downloaded at query time. It has not been tested here with a real model.

## Adding documents

Put `.md`, `.txt` or `.pdf` files in `data/sample_docs/` (or pass `--docs DIR`). Start each with
metadata, as `---` front matter or leading `Key: value` lines (first page for PDFs):

    doc_id, title, version, status (active | superseded | draft),
    authority (policy | procedure | note), effective_date, role_access

A missing `role_access` means admin only. Add `{access: manager, admin}` to a Markdown heading to
restrict that section; a section can narrow access but never widen it.

## Planted problems in the sample corpus

| Problem | Where | Handling |
|---|---|---|
| Superseded leave numbers | `hr_leave_policy_2023.md` | excluded from search by default |
| Informal notes contradict policy | `hr_manager_faq_notes.txt` | ranked below policy, warning shown |
| Receipt threshold INR 500 vs 1,000 | expense policy vs travel SOP | **not detected**; policy is ranked first |
| Manager-only and admin-only rules | leave section 6, IT runbook | filtered before ranking |

## Limitations

- Embeddings match spelling, not meaning: "vacation" does not find "annual leave".
- Offline abstention needs every topic word of a question to appear in the evidence (`query.py`
  lists exempt framing words and synonyms). Unlisted wording causes false refusals, and a passage
  that merely mentions every word can still be answered wrongly.
- Offline answers are quoted lines, not composed prose. They can cover a two-part question but cannot reason across facts.
- `--user-role` is trusted as given. A real service must derive it from authentication.
- PDFs need a text layer and numbered headings (`1. TITLE`, `2.1 Title`); no OCR or PDF table parsing.
- Vector search scans every allowed chunk, which suits thousands of chunks, not millions.
