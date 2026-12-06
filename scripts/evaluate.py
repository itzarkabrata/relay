"""Run plan -> approve v1 -> all five days -> 18 cases, with the model chosen in .env.

    uv run python scripts/evaluate.py

Uses a fresh database each time (outputs/eval.db). Writes outputs/evaluation.md and prints it.
The cases are my own reading of the data pack, not an official answer key."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from relay.evaluation import run_evaluation, to_markdown
from relay.llm import LLM
from relay.trace import Tracer

llm = LLM()
print("Using:", llm.label, "(18 cases, about 20 model calls on a cold cache)\n")
(ROOT / "outputs").mkdir(exist_ok=True)
tracer = Tracer(jsonl_path=ROOT / "outputs" / "trace_eval.jsonl")
diag: list[str] = []
results = run_evaluation(llm, ROOT / "data", ROOT / "outputs", tracer=tracer, diagnostics=diag)
md = to_markdown(results, llm.label, diag)
(ROOT / "outputs" / "evaluation.md").write_text(md, encoding="utf-8")
print(md)
print("Written to outputs/evaluation.md; trace in outputs/trace_eval.jsonl")
sys.exit(0 if all(r.passed for r in results) else 1)