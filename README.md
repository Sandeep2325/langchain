# AI Career Agent

An AI career coach built with LangChain, LangGraph, Claude and FastAPI. Upload your resume, find jobs, see how well you match, practise mock interviews and get a learning plan. The agent decides for itself which tools to call; it doesn't follow a fixed sequence.

| Stage | What it adds |
|---|---|
| 1 · Basic agent | Tool-calling agent (`create_agent`) with resume analysis, job analysis and match scoring |
| 2 · Resume intelligence | PDF upload → text (PyMuPDF) → chunks → local embeddings (FastEmbed) → Chroma; RAG search over your resume |
| 3 · Jobs and storage | Users with token auth, SQLite storage, job search behind a provider interface, application tracker, conversation memory that survives restarts |
| 4 · Interview coach | Personalised questions, one-at-a-time mock interviews, scored feedback, learning plans, long-term progress memory |
| 5 · Advanced | LangGraph workflow (parallel steps, branching, retries, checkpoints), human approval before saving, streaming responses |

## Setup (once)

Requires Python 3.11+. No database server or Docker is needed: data lives in `data/` (git-ignored).

```bash
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and set `ANTHROPIC_API_KEY`. Keep the key in `.env` only, because git ignores that file and commits `.env.example`.

The first resume upload downloads a small embedding model (~70 MB) into `data/models/`.

## Run the server

Run these from the project root, the folder that contains `app/`:

```bash
source env/bin/activate
uvicorn app.main:app --reload
```

- The server starts at http://127.0.0.1:8000.
- **If port 8000 is already taken** by another app, pick a free port: `uvicorn app.main:app --reload --port 8010`, then use `8010` in every URL below.
- Always open the pages **through the server** (`http://127.0.0.1:<port>/…`). Opening `app/static/*.html` as a file won't work.
- `--reload` restarts the server when you edit code; it doesn't watch `.env`, so restart after changing it.
- To run without activating the venv, use `env/bin/uvicorn app.main:app --reload`. Stop with `Ctrl+C`.

Check that it's up:

```bash
curl -s localhost:8000/health
```

## Try it in the browser

Open **http://127.0.0.1:8000/**. The test console signs you in automatically as a guest, streams replies as they're written, and shows the tools the agent called.

1. **Upload PDF…** to add your resume. To get a sample, run `env/bin/python scripts/make_sample_resume.py` and upload `sample_resume.pdf`.
2. **Find Python full stack jobs + match**: the agent chains `search_jobs` → `analyze_resume` → `analyze_job_description` → `calculate_match_score`.
3. **Did I use PostgreSQL?**: answered with `search_resume`, which searches your resume's chunks.
4. **Save the best job**: the agent pauses and shows an approval card. Nothing is saved until you click **Approve**.
5. **Mock interview**: questions aimed at your gaps, one at a time; each answer is scored with `evaluate_answer` and stored.
6. **Prepare application** (top right): runs the LangGraph workflow for a job id and stops for your approval.

**http://127.0.0.1:8000/how-it-works** is a beginner's walkthrough with an animated request flow: every HTTP call, agent decision, tool call and Claude call, with the real data and the source code that runs at each step. Its live mode animates your own message.

**http://127.0.0.1:8000/docs** lists every endpoint.

## How it works

### The agent (`app/agents/career_agent.py`)

`create_agent()` gives Claude 12 tools and a system prompt; Claude decides which to call and in what order.

| Area | Tools |
|---|---|
| Resume | `analyze_resume` (structured profile), `search_resume` (RAG) |
| Jobs | `search_jobs`, `get_job_details`, `analyze_job_description`, `calculate_match_score` (plain Python) |
| Applications | `save_application` (needs approval), `list_applications` |
| Interview | `generate_questions`, `evaluate_answer`, `create_learning_plan`, `get_interview_progress` |

Tools receive the signed-in user and active resume through **runtime context** (`ToolRuntime[CareerContext]`). Claude never sees or sets these, so it can't reach another user's data by inventing an id.

Middleware wraps every model and tool call:

- **Context limits:** old tool results are cleared from what's sent to Claude, and long threads are summarized (see below).
- **Human in the loop:** `HumanInTheLoopMiddleware` pauses before `save_application`. `POST /chat/approve` resumes with approve or reject.
- **Retries:** Claude calls and Claude-backed tools retry with exponential backoff. `save_application` is never retried, so it can't save twice.

**Memory:** short-term memory is the conversation, checkpointed by LangGraph's `SqliteSaver` in `data/checkpoints.db`, so it survives restarts. Long-term memory is ordinary tables: interview scores and learning plans are available in every later conversation.

### Resume RAG (`app/services/vector_service.py`)

Upload → PyMuPDF extracts text → `RecursiveCharacterTextSplitter` makes overlapping chunks → FastEmbed (`BAAI/bge-small-en-v1.5`, runs locally, no API key) embeds them → Chroma stores them in `data/chroma/`. `search_resume` embeds the question the same way and returns the closest chunks, filtered to that user's resume.

### The workflow (`app/workflows/prepare_application.py`)

The chat agent lets Claude choose its steps. This LangGraph workflow fixes them instead, which suits a known, repeatable process:

```mermaid
graph TD;
  start([start]) --> load_inputs
  load_inputs --> analyze_resume
  load_inputs --> analyze_job
  analyze_resume --> score
  analyze_job --> score
  score -. "score < 60" .-> learning_plan
  score -. "score ≥ 60" .-> interview_prep
  learning_plan --> interview_prep
  interview_prep --> approval
  approval -. approved .-> save_application
  approval -. rejected .-> done([end])
  save_application --> done
```

- `analyze_resume` and `analyze_job` run **in parallel**; `score` waits for both.
- Nodes that call Claude have a **RetryPolicy** (3 attempts, exponential backoff).
- Every step is **checkpointed**. `approval` calls `interrupt()`, so the run waits, for hours if needed, until `POST /workflows/{id}/decision`.
- Nothing is saved, including the learning plan, unless the reviewer approves.

### Jobs (`app/services/job_service.py`)

`JOB_PROVIDER=mock` (default) searches 20 bundled **sample listings with fictional companies** in `app/data/jobs.json`, so everything works offline. A real provider (JSearch, Adzuna, …) needs only `search()` and `get()`; register it in `get_job_provider()`.

## API

All endpoints except `/health`, `/users` and `/jobs/*` need `Authorization: Bearer <token>`.

```bash
# Create a user (the token is shown once)
TOKEN=$(curl -s -X POST localhost:8000/users -H 'content-type: application/json' -d '{"name":"Me"}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["token"])')

# Upload a resume
curl -s -X POST localhost:8000/resumes -H "Authorization: Bearer $TOKEN" -F "file=@sample_resume.pdf"

# Chat (or POST /chat/stream for server-sent events)
curl -s localhost:8000/chat -H "Authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  -d '{"message": "Find Python full stack jobs and tell me how I match the best one"}'
```

| Endpoint | Purpose |
|---|---|
| `POST /users`, `GET /me` | Create a user and get a token; who am I |
| `POST /resumes`, `GET /resumes`, `GET /resumes/{id}/search?q=` | Upload a PDF; list; semantic search |
| `GET /jobs/search?q=&location=&remote_only=&seniority=`, `GET /jobs/{id}` | Job search and details |
| `GET /applications`, `PATCH /applications/{id}` | Application tracker |
| `GET /interview/answers`, `GET /learning-plans` | Interview history and saved plans |
| `POST /chat`, `POST /chat/stream` | One agent turn: JSON, or streamed as `token` / `tool_call` / `tool_result` / `done` events |
| `POST /chat/approve` | Approve or reject paused tool calls: `{"thread_id": "...", "decisions": [{"type": "approve"}]}` |
| `POST /workflows/prepare`, `GET /workflows/{id}`, `POST /workflows/{id}/decision` | Run the prepare-application workflow, check it, approve or reject |
| `GET /workflows/graph` | The workflow as a Mermaid diagram |
| `GET /threads` | Your conversations |

A chat response includes `reply`, `thread_id`, `tool_calls`, a per-step `trace`, `history_count` / `history_after`, `duration_ms` and `pending_approval`.

## Long conversations

Every turn sends the whole conversation to Claude, so without limits a thread gets slower and more expensive each turn, and eventually fails. Two middlewares in `_middleware()` prevent that:

- **Clear old tool results:** once a request passes `CLEAR_TOOL_RESULTS_AT_TOKENS` (default 30,000), older tool results are replaced with `[cleared]` in what's sent to Claude. The newest `KEEP_TOOL_RESULTS` (3) stay. Memory keeps the originals.
- **Summarize:** once the stored conversation passes `SUMMARIZE_AT_TOKENS` (60,000), Claude summarizes the older messages and the summary replaces them in memory. The latest `KEEP_RECENT_MESSAGES` (20) stay word for word.

To watch summarization happen, start the server with tiny limits:

```bash
SUMMARIZE_AT_TOKENS=2500 KEEP_RECENT_MESSAGES=4 env/bin/uvicorn app.main:app --reload
```

## Tests

```bash
env/bin/python -m pytest
```

The tests never call Claude: models are replaced with scripted fakes. They cover auth and per-user isolation, PDF upload and real embedding search, job search, the approval pause (approve, reject, other users), and every branch of the workflow. They use a throwaway data directory.

## Configuration

All settings are in `.env` (see `.env.example`): model, data directory, embedding model and chunk sizes, job provider, the workflow's learning-plan threshold, and the context limits above.

## Not done yet

- Postgres instead of SQLite (swap the SQLAlchemy URL and use `PostgresSaver`)
- A live job-search provider (only the sample data is built in)
- A full frontend; the test console is for development
- Deleting old conversations, rate limiting per user
