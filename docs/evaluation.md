# Evaluation results

`uv run python scripts/evaluate.py` runs the plan and all five days from the data pack, then checks 18 cases against the **stored result**
(database and plan), not against the model's wording. The cases are my own reading of the data pack, which has no answer key. Each row says what a
correct system does, what the system produced, and whether that is right.

## Hosted model, during development (`gemini-3.5-flash-lite`, declared fallback)

18 of 18 right. It took several rounds: rate limits, empty answers and an unnamed person reported as a named correction were found by this
evaluation and fixed in the code. One harmless retry remained on day 3, where the model briefly read a client email as a trainee's payer consent and
the check rejected it.

## Local model (`qwen2.5:3b` via Ollama, the model the demo uses)

[PASTE the table from `outputs/evaluation.md` here after running `scripts/evaluate.py` with `LLM_PROVIDER=ollama`.]

Reading the table: **right** means the stored result matched what a correct system produces. A **wrong** row names the trap and what the model got wrong; the
"Model problems" list under the table usually explains it (broken output, a rejected quote, low confidence).