import pytest

from relay.evaluation import CASES, run_evaluation, to_markdown
from relay.llm import LLM, LLMSettings
from test_graph import DATA, ScriptedModel

pytestmark = pytest.mark.skipif(not (DATA / "updates").exists(), reason="copy the data pack into data/ first")


def llm_with(model):
    return LLM(LLMSettings(provider="gemini", max_retries=1, google_api_key="x"), model=model, sleep=lambda s: None)


def test_there_are_eighteen_cases_with_unique_titles():
    assert len(CASES) == 18 and len({c[0] for c in CASES}) == 18


def test_all_cases_pass_when_the_model_reads_the_messages_correctly(tmp_path):
    res = run_evaluation(llm_with(ScriptedModel()), DATA, tmp_path)
    bad = [(r.id, r.title, r.detail) for r in res if not r.passed]
    assert not bad, bad
    assert "18 of 18" in to_markdown(res, "scripted")


def test_a_model_that_misreads_a_message_makes_the_matching_case_fail(tmp_path):
    class Careless(ScriptedModel):
        def with_structured_output(self, schema):
            inner = super().with_structured_output(schema)

            class R:
                def invoke(s, messages):
                    out = inner.invoke(messages)
                    # reads Sourav's third no-contact note as a cheerful contact: the drop should never be proposed
                    if hasattr(out, "events"):
                        for e in out.events:
                            if e.evidence_quote == "Sourav: 3rd day no contact":
                                e.kind = type(e.kind)("contact_made")
                    return out
            return R()
    res = run_evaluation(llm_with(Careless()), DATA, tmp_path)
    failed = {r.id for r in res if not r.passed}
    assert 10 in failed and len(failed) < 18


def test_when_plan_v1_cannot_be_approved_every_case_fails_with_the_reason(tmp_path):
    res = run_evaluation(LLM(LLMSettings(provider="off")), DATA, tmp_path)
    assert not any(r.passed for r in res) and "not ready for approval" in res[0].detail