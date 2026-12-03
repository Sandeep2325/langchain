from app.services.job_service import MockJobProvider
from app.tools.job_tools import score_match


def test_score_weights_required_and_nice_to_have():
    r = score_match(["Python", "fastapi", "React.js", "SQL"], ["Python", "FastAPI", "PostgreSQL", "Docker"], ["React.js", "AWS"])
    assert r["score"] == 50  # 2/4 of 80 + 1/2 of 20
    assert r["missing_required"] == ["PostgreSQL", "Docker"]


def test_mock_search_ranks_title_matches_first():
    jobs = MockJobProvider().search("python full stack", limit=3)
    assert jobs and "Python" in jobs[0]["title"]
    assert {"id", "title", "company", "required_skills"} <= jobs[0].keys()


def test_mock_search_filters():
    p = MockJobProvider()
    assert all(j["remote"] for j in p.search("engineer", remote_only=True, limit=10))
    assert all(j["seniority"] == "junior" for j in p.search("developer", seniority="junior", limit=10))
    assert all("Pune" in j["location"] for j in p.search("engineer", location="Pune", limit=10))
    assert p.search("zzzz-no-such-skill") == []
    assert p.get("job-001")["id"] == "job-001" and p.get("nope") is None
