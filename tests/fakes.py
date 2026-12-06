"""Test helpers shared by the agent tests: a fake chat model that follows a script."""
from relay.llm import LLM, LLMSettings


class FakeModel:
    """Stands in for a LangChain chat model. `script` = things to return or raise, in order."""

    def __init__(self, script):
        self.script, self.prompts = list(script), []

    def with_structured_output(self, schema):
        outer = self

        class Runnable:
            def invoke(self, messages):
                outer.prompts.append(messages[1][1])
                item = outer.script.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item
        return Runnable()


def fake_llm(script, *, store=None, provider="gemini", retries=2):
    s = LLMSettings(provider=provider, max_retries=retries, google_api_key="fake")
    return LLM(s, store=store, model=FakeModel(script), sleep=lambda _s: None)