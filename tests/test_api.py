from tests.conftest import make_pdf, new_user


def test_endpoints_require_a_token(client):
    assert client.get("/me").status_code == 401
    assert client.post("/chat", json={"message": "hi"}).status_code == 401
    assert client.get("/me", headers={"Authorization": "Bearer wrong"}).status_code == 401


def test_upload_resume_and_search_it(client, auth):
    r = client.post("/resumes", headers=auth, files={"file": ("cv.pdf", make_pdf(), "application/pdf")})
    assert r.status_code == 201, r.text
    resume = r.json()
    assert resume["pages"] == 1 and resume["chunks"] >= 1
    assert client.get("/resumes", headers=auth).json()[0]["id"] == resume["id"]

    hits = client.get(f"/resumes/{resume['id']}/search", headers=auth, params={"q": "database schema design"}).json()
    assert hits["matches"] and "PostgreSQL" in " ".join(m["text"] for m in hits["matches"])


def test_rejects_non_pdf_and_empty_pdf(client, auth):
    r = client.post("/resumes", headers=auth, files={"file": ("cv.txt", b"hello", "text/plain")})
    assert r.status_code == 400
    r = client.post("/resumes", headers=auth, files={"file": ("cv.pdf", b"not a pdf", "application/pdf")})
    assert r.status_code == 400
    r = client.post("/resumes", headers=auth, files={"file": ("cv.pdf", make_pdf(" "), "application/pdf")})
    assert r.status_code == 400


def test_users_cannot_see_each_others_data(client):
    a, _ = new_user(client, "A")
    b, _ = new_user(client, "B")
    rid = client.post("/resumes", headers=a, files={"file": ("cv.pdf", make_pdf(), "application/pdf")}).json()["id"]
    assert client.get(f"/resumes/{rid}/search", headers=b, params={"q": "python"}).status_code == 404
    assert client.get("/resumes", headers=b).json() == []


def test_jobs_and_applications(client, auth):
    jobs = client.get("/jobs/search", params={"q": "fastapi"}).json()["results"]
    assert jobs
    assert client.get(f"/jobs/{jobs[0]['id']}").json()["description"]
    assert client.get("/jobs/job-999").status_code == 404
    assert client.get("/applications", headers=auth).json() == []


def test_source_endpoint_is_allowlisted(client):
    assert client.get("/source/app/agents/career_agent.py").status_code == 200
    for bad in (".env", "../.env", "app/../.env", "data/career.db"):
        assert client.get(f"/source/{bad}").status_code == 404
