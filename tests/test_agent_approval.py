"""The agent pauses before save_application and only saves after approval.

Claude is replaced by a scripted fake that asks for save_application, so this
tests the approval plumbing, not the model's judgement.
"""

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

import app.agents.career_agent as ca


class ScriptedModel(GenericFakeChatModel):
    def bind_tools(self, *a, **k):
        return self


def _script():
    save = AIMessage(content="", tool_calls=[{"id": "call_1", "name": "save_application",
                                               "args": {"job_id": "job-001", "match_score": 46, "notes": "Good fit"}}])
    while True:
        yield save
        yield AIMessage(content="Done. It's in your tracker.")


@pytest.fixture
def fake_agent(monkeypatch):
    model = ScriptedModel(messages=_script())
    monkeypatch.setattr(ca, "get_llm", lambda: model)
    ca.get_agent.cache_clear()
    yield
    ca.get_agent.cache_clear()


def test_save_waits_for_approval_then_saves(client, auth, fake_agent):
    r = client.post("/chat", headers=auth, json={"message": "Save job-001 please"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["pending_approval"][0]["name"] == "save_application"
    assert client.get("/applications", headers=auth).json() == []  # nothing saved yet

    # A new message is refused while an approval is pending.
    assert client.post("/chat", headers=auth, json={"message": "hi", "thread_id": body["thread_id"]}).status_code == 409

    r = client.post("/chat/approve", headers=auth,
                    json={"thread_id": body["thread_id"], "decisions": [{"type": "approve"}]})
    assert r.status_code == 200, r.text
    assert r.json()["pending_approval"] == []
    apps = client.get("/applications", headers=auth).json()
    assert len(apps) == 1 and apps[0]["job_id"] == "job-001" and apps[0]["match_score"] == 46


def test_rejected_save_writes_nothing(client, auth, fake_agent):
    tid = client.post("/chat", headers=auth, json={"message": "Save job-001"}).json()["thread_id"]
    r = client.post("/chat/approve", headers=auth,
                    json={"thread_id": tid, "decisions": [{"type": "reject", "message": "Not this one"}]})
    assert r.status_code == 200
    assert client.get("/applications", headers=auth).json() == []


def test_threads_belong_to_their_owner(client, auth, fake_agent):
    from tests.conftest import new_user
    tid = client.post("/chat", headers=auth, json={"message": "Save job-001"}).json()["thread_id"]
    other, _ = new_user(client, "Mallory")
    assert client.post("/chat/approve", headers=other,
                       json={"thread_id": tid, "decisions": [{"type": "approve"}]}).status_code == 404
