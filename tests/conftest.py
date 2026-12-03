"""Tests run against a throwaway data directory and never call Claude.

Models are replaced with scripted fakes; the embedding model is real (local).
"""

import os
import tempfile

_tmp = tempfile.mkdtemp(prefix="career-agent-test-")
os.environ["DATA_DIR"] = _tmp
os.environ["ANTHROPIC_API_KEY"] = "test-key-not-used"
# Share the embedding model download across test runs.
os.environ.setdefault("FASTEMBED_CACHE_PATH", os.path.expanduser("~/.cache/career-agent-models"))

import pymupdf  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

RESUME = """Priya Sharma - Software Engineer
Experience
Backend Developer, Acme Corp (2022 - present). Built REST APIs in Python with FastAPI and Django.
Designed PostgreSQL schemas and wrote unit tests with pytest.
Intern, Beta Labs (2021). Built React dashboards in JavaScript.
Projects
Expense tracker using FastAPI and React. CLI log parser in Python.
Skills: Python, FastAPI, Django, PostgreSQL, React, JavaScript, Git, pytest"""


def make_pdf(text: str = RESUME) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((50, 60), text, fontsize=10)
    return doc.tobytes()


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as c:  # runs the lifespan, which creates the tables
        yield c


def new_user(client, name="Tester"):
    r = client.post("/users", json={"name": name})
    assert r.status_code == 201
    return {"Authorization": f"Bearer {r.json()['token']}"}, r.json()["user"]


@pytest.fixture
def auth(client):
    return new_user(client)[0]
