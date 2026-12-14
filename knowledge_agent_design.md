# knowledge_agent: design decisions (updated 2026-12-14)

## Decisions
- Storage: one SQLite file (chunk metadata and vectors). Runtime dependencies: pypdf, pydantic.
- Idempotency: stable chunk IDs plus a per-file fingerprint; one transaction per run.
- Chunking: by heading or numbered section, about 700 characters with 120 overlap; PDF page numbers kept.
- Access: role filter applied first; missing role_access means admin only; section tags can only narrow access.
- Retrieval: BM25 over allowed chunks only + vector similarity, RRF (k=60), rerank of top 20. Compound questions are also retrieved part by part (query.py).
- Generation: offline extractive backend by default; Claude API backend is opt-in because it sends chunks off the machine.
- Offline abstention: each part of a question needs evidence, and every topic word must appear in it (framing words and a small synonym glossary are exempt/mapped).
- Verification: chunk_id must be among retrieved; quote must be found and is replaced by the source lines; figures must appear in a verified quote; no valid citation means abstention.

## Offline results (extractive backend), before -> after the 2026-12-14 change
| Set | Passed | Abstention P / R | Over-abstention | Citation recall | Fact recall | Leaks |
|---|---|---|---|---|---|---|
| eval_dataset (25, used to design the fix) | 16 -> 25 | 0.70/0.78 -> 1.00/1.00 | 0.19 -> 0.00 | 0.75 -> 1.00 | 0.69 -> 1.00 | 0 -> 0 |
| eval_heldout (20, written before the fix, same author) | 12 -> 16 | 0.57/0.50 -> 0.70/0.88 | 0.25 -> 0.25 | 0.75 -> 0.75 | 0.67 -> 0.75 | 0 -> 0 |

Treat the held-out row as the realistic one. Its failures have now been read, so write new cases before further tuning.

## Open limitations
- The every-topic-word rule refuses ordinary rewordings ("sick leave allowance", "told" for "escalated").
- Near-miss still answered: "bereavement leave" entitlement.
- More citations per answer (1.15 -> 1.88 on the original set), some irrelevant; no citation precision metric yet.
- Verification does not check that a real quote supports the sentence citing it.
- Claude API backend (including new prompt rules) and cross-encoder tested only with stand-ins.
- Vectors are not semantic. Contradictions between active documents are not detected.
- Role is passed by the caller; a real service must take it from authentication.

## Next
Run both sets with the model backend; add citation precision; write fresh cases.
