"""The prepare-application graph: branching, the approval pause and resuming.

The Claude-backed analyses are replaced with fixed results.
"""

import pytest

import app.workflows.prepare_application as wf
from app.schemas.request import (
    InterviewQuestion,
    InterviewQuestions,
    JobRequirements,
    LearningPlanOut,
    ResumeProfile,
    WeekPlan,
)
from tests.conftest import make_pdf


@pytest.fixture
def fake_llm(monkeypatch):
    calls = []
    monkeypatch.setattr(wf, "analyze_resume_text", lambda t: ResumeProfile(skills=["Python", "FastAPI", "React", "PostgreSQL"]))
    monkeypatch.setattr(wf, "analyze_job_text", lambda t: JobRequirements(
        title="Python Full Stack Developer",
        required_skills=["Python", "FastAPI", "React", "TypeScript", "PostgreSQL", "Docker", "AWS"],
        nice_to_have=["Redis"]))

    def plan(role, gaps, **kw):
        calls.append(("plan", gaps))
        return LearningPlanOut(target_role=role, total_weeks=4, hours_per_week=8, first_step="Install Docker",
                               weeks=[WeekPlan(week=1, focus="Docker", goals=["Containerise an app"],
                                               resources=["Docker docs"], practice_project="Dockerise a FastAPI app")])

    def questions(role, job_text, focus_skills=None, count=5, **kw):
        calls.append(("questions", focus_skills))
        return InterviewQuestions(questions=[InterviewQuestion(question="Explain Docker layers", skill="Docker",
                                                               kind="technical", difficulty="medium",
                                                               what_good_looks_like="Caching, image size")])

    monkeypatch.setattr(wf, "build_learning_plan", plan)
    monkeypatch.setattr(wf, "generate_interview_questions", questions)
    return calls


def _resume(client, auth):
    return client.post("/resumes", headers=auth, files={"file": ("cv.pdf", make_pdf(), "application/pdf")}).json()["id"]


def test_low_score_builds_plan_then_waits_for_approval(client, auth, fake_llm):
    _resume(client, auth)
    r = client.post("/workflows/prepare", headers=auth, json={"job_id": "job-001"})
    assert r.status_code == 200, r.text
    st = r.json()
    assert st["status"] == "awaiting_approval" and st["next"] == ["approval"]
    assert st["match"]["score"] == 46  # 4/7 of 80, 0/1 of 20
    assert [c[0] for c in fake_llm] == ["plan", "questions"]
    assert fake_llm[1][1] == ["TypeScript", "Docker", "AWS"]  # questions target the gaps
    assert client.get("/applications", headers=auth).json() == []

    r = client.post(f"/workflows/{st['workflow_id']}/decision", headers=auth, json={"approve": True, "notes": "apply this week"})
    st = r.json()
    assert st["status"] == "saved" and st["application"]["match_score"] == 46
    assert client.get("/applications", headers=auth).json()[0]["notes"] == "apply this week"
    assert client.get("/learning-plans", headers=auth).json()[0]["target_role"] == "Python Full Stack Developer"
    # Can't decide twice.
    assert client.post(f"/workflows/{st['workflow_id']}/decision", headers=auth, json={"approve": True}).status_code == 409


def test_high_score_skips_plan_and_reject_saves_nothing(client, auth, fake_llm, monkeypatch):
    monkeypatch.setattr(wf, "analyze_resume_text", lambda t: ResumeProfile(
        skills=["Python", "FastAPI", "React", "TypeScript", "PostgreSQL", "Docker", "AWS"]))
    _resume(client, auth)
    st = client.post("/workflows/prepare", headers=auth, json={"job_id": "job-001"}).json()
    assert st["match"]["score"] == 80 and st["learning_plan"] is None
    assert [c[0] for c in fake_llm] == ["questions"]
    st = client.post(f"/workflows/{st['workflow_id']}/decision", headers=auth, json={"approve": False}).json()
    assert st["status"] == "not_saved"
    assert client.get("/applications", headers=auth).json() == []
    assert client.get("/learning-plans", headers=auth).json() == []


def test_workflow_needs_resume_and_valid_job(client, auth, fake_llm):
    assert client.post("/workflows/prepare", headers=auth, json={"job_id": "job-001"}).status_code == 400
    _resume(client, auth)
    assert client.post("/workflows/prepare", headers=auth, json={"job_id": "job-999"}).status_code == 404


def test_graph_shape():
    m = wf.mermaid()
    for node in ("load_inputs", "analyze_resume", "analyze_job", "score", "learning_plan", "interview_prep", "approval", "save_application"):
        assert node in m
