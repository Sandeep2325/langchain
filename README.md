# AI Career Agent

A LangChain agent behind FastAPI that decides which tools to call to analyse a resume, analyse a job description, and score the match.

**Stage 1** (current): 3 tools, Claude via `langchain-anthropic`, in-memory conversation memory.

## Setup (once)

Requires Python 3.11+.

```bash
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Open `.env` and set `ANTHROPIC_API_KEY`. Keep the key in `.env` only, because git ignores that file and commits `.env.example`.

## Run the server

Run these from the project root, the folder that contains `app/`:

```bash
source env/bin/activate
uvicorn app.main:app --reload
```

- The server starts at http://127.0.0.1:8000.
- `--reload` restarts the server when you edit code. Leave it off in production.
- **If port 8000 is already taken** by another app, pick a free port: `uvicorn app.main:app --reload --port 8010`, then use `8010` in every URL below.
- Always open the pages **through the server** (`http://127.0.0.1:<port>/…`). Opening `app/static/*.html` as a file won't work, because the animation, examples and code snippets are loaded from the server.
- To use another port or accept connections from other machines, run `uvicorn app.main:app --reload --host 0.0.0.0 --port 8080`.
- To run without activating the venv, use `env/bin/uvicorn app.main:app --reload`.
- To stop the server, press `Ctrl+C`.
- If you change `.env`, restart the server. `--reload` only watches code, not `.env`.

Check that it's up:

```bash
curl -s localhost:8000/health
```

The health check should return `{"status":"ok","model":"claude-sonnet-5-5"}`.

## Test it in the browser

With the server running, open **http://127.0.0.1:8000/**. The test console:

- shows whether the server is up and which model it's using
- lists the tools the agent called for each reply (click one to see its arguments)
- keeps the conversation across messages; **New conversation** starts a fresh thread
- has buttons that paste a sample resume, job description and question

A quick check that the agent is working:

1. Send `hi`. It should reply with **no tools called**.
2. Click the three sample buttons, then send. It should call `analyze_resume`, `analyze_job_description` and `calculate_match_score`, then explain the score.
3. Send `What should I learn first?`. It should answer from memory with **no tools called**.

For a beginner's walkthrough of what happens inside the agent, open **http://127.0.0.1:8000/how-it-works**. It's also linked from the test console header. Its animated request flow replays recorded examples, or sends your own message and animates every HTTP request, Python call, Claude call and tool call from the real `trace` that `/chat` returns.

## Use the API

Open the interactive API docs at http://127.0.0.1:8000/docs, or call the API directly:

```bash
curl -s localhost:8000/chat -H 'content-type: application/json' \
  -d '{"message": "Here is my resume: ... and the job: ... How well do I match?"}'
```

The response includes `thread_id` (send it back to continue the conversation) and `tool_calls` (the tools the agent chose this turn).

## Long conversations

Every turn sends the whole conversation to Claude, so without limits a thread gets slower and more expensive each turn, and eventually fails. Two LangChain middlewares in `_context_middleware()` (`app/agents/career_agent.py`) prevent that:

- **Clear old tool results:** once a request passes `CLEAR_TOOL_RESULTS_AT_TOKENS` (default 30,000), older tool results are replaced with `[cleared]` in what's sent to Claude. The newest `KEEP_TOOL_RESULTS` (3) stay. Memory keeps the originals.
- **Summarize:** once the stored conversation passes `SUMMARIZE_AT_TOKENS` (60,000), Claude summarizes the older messages and the summary replaces them in memory. The latest `KEEP_RECENT_MESSAGES` (20) stay word for word.

Change the thresholds in `.env` (see `.env.example`). To watch summarization happen, start the server with tiny limits:

```bash
SUMMARIZE_AT_TOKENS=2500 KEEP_RECENT_MESSAGES=4 env/bin/uvicorn app.main:app --reload
```

## Layout

| Path | What |
|---|---|
| `app/agents/career_agent.py` | `create_agent` setup, system prompt, `run_agent()` |
| `app/tools/resume_tools.py` | `analyze_resume` (LLM structured output) |
| `app/tools/job_tools.py` | `analyze_job_description` (LLM), `calculate_match_score` (plain Python) |
| `app/services/llm_service.py` | model factory + structured-extraction helper |
| `app/api/routes.py` | `POST /chat`, `GET /health` |

## Roadmap

2. PDF upload (PyMuPDF) + Chroma RAG · 3. Job search API + Postgres · 4. Mock interview tools · 5. LangGraph workflow with human approval
