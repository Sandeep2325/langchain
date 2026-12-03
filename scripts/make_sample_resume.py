"""Write a one-page sample resume PDF, handy for trying the upload."""

import sys

import pymupdf

TEXT = """Priya Sharma - Software Engineer
Experience
Backend Developer, Acme Corp (2022 - present). Built REST APIs in Python with FastAPI and Django.
Designed PostgreSQL schemas and wrote unit tests with pytest.
Intern, Beta Labs (2021). Built React dashboards in JavaScript.
Projects
Expense tracker using FastAPI and React. CLI log parser in Python.
Skills: Python, FastAPI, Django, PostgreSQL, React, JavaScript, Git, pytest"""

out = sys.argv[1] if len(sys.argv) > 1 else "sample_resume.pdf"
doc = pymupdf.open()
doc.new_page().insert_text((50, 60), TEXT, fontsize=10)
doc.save(out)
print(out)
