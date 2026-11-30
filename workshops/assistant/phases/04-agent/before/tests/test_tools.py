"""Escalation in ask_local_first, offline: ask_model is swapped for a fake."""

from assistant import tools

LOCAL = "qwen2.5:7b-instruct"


def fake_models(local_answer: str, calls: list[str]):
    """A stand-in for ask_model: records which model was asked, never calls one."""

    def fake(prompt, base_url, api_key, model):
        calls.append(model)
        return local_answer if model == LOCAL else "- hosted summary"

    return fake


def test_escalates_to_hosted_when_local_fails(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(tools, "ask_model", fake_models("error: down", calls))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("HOSTED_MODEL", "fake-hosted")

    answer = tools.ask_local_first("summarize")

    assert answer == "- hosted summary"
    assert calls == [LOCAL, "fake-hosted"]


def test_stays_local_when_local_works(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(tools, "ask_model", fake_models("- local summary", calls))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("HOSTED_MODEL", "fake-hosted")

    answer = tools.ask_local_first("summarize")

    assert answer == "- local summary"
    assert calls == [LOCAL]


def test_never_escalates_without_a_key(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr(tools, "ask_model", fake_models("error: down", calls))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("HOSTED_MODEL", "fake-hosted")

    answer = tools.ask_local_first("summarize")

    assert answer.startswith("error:")
    assert calls == [LOCAL]
