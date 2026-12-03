// Animated sequence diagram of one /chat turn.
// Builds steps from the `trace` that /chat returns, then plays them as packets
// moving between lanes, with the real request/response payload for each step.

(() => {
  const LANES = [
    { id: "browser", name: "Browser",    sub: "index.html",       tone: "app" },
    { id: "api",     name: "FastAPI",    sub: "api/routes.py",    tone: "app" },
    { id: "memory",  name: "Memory",     sub: "SqliteSaver",      tone: "py" },
    { id: "agent",   name: "Agent loop", sub: "create_agent()",   tone: "lc" },
    { id: "tools",   name: "Tools",      sub: "app/tools/",       tone: "py" },
    { id: "claude",  name: "Claude API", sub: "api.anthropic.com", tone: "claude" },
  ];
  const LANE_X = Object.fromEntries(LANES.map((l, i) => [l.id, 60 + i * 120]));
  const TONE = Object.fromEntries(LANES.map((l) => [l.id, l.tone]));
  // Tools that make their own Claude call (structured output) via analysis_service.
  const LLM_TOOLS = {
    analyze_resume: { schema: "ResumeProfile", fn: "analyze_resume_text",
      prompt: "Extract the candidate profile from this resume. Only include facts stated in the text. <resume>…</resume>" },
    analyze_job_description: { schema: "JobRequirements", fn: "analyze_job_text",
      prompt: "Extract the requirements from this job description. Separate must-have skills from preferred/bonus ones. <job_description>…</job_description>" },
    generate_questions: { schema: "InterviewQuestions", fn: "generate_interview_questions",
      prompt: "Write N interview questions for a <role> candidate… Prioritise these skills, which may be gaps… <job_description>…</job_description>" },
    evaluate_answer: { schema: "AnswerEvaluation", fn: "evaluate_interview_answer",
      prompt: "You are a fair but demanding technical interviewer. Score the candidate's answer… <question>…</question><answer>…</answer>" },
    create_learning_plan: { schema: "LearningPlanOut", fn: "build_learning_plan",
      prompt: "Create a N-week learning plan, H hours per week, to prepare for a <role> role. Skills to learn…" },
  };
  const TOOL_SRC = {
    analyze_resume: "app/tools/resume_tools.py", search_resume: "app/tools/resume_tools.py",
    search_jobs: "app/tools/job_tools.py", get_job_details: "app/tools/job_tools.py",
    analyze_job_description: "app/tools/job_tools.py", calculate_match_score: "app/tools/job_tools.py",
    save_application: "app/tools/application_tools.py", list_applications: "app/tools/application_tools.py",
    generate_questions: "app/tools/interview_tools.py", evaluate_answer: "app/tools/interview_tools.py",
    create_learning_plan: "app/tools/interview_tools.py", get_interview_progress: "app/tools/interview_tools.py",
  };
  const TOOL_FILE = Object.fromEntries(Object.entries(TOOL_SRC).map(([k, v]) => [k, v.replace("app/", "")]));
  const TOOL_NAMES = Object.keys(TOOL_SRC);
  // What tools that don't call Claude actually do, and the code that does it.
  const PLAIN_TOOLS = {
    calculate_match_score: { text: "This tool is plain Python: set overlap, with required skills worth 80 points and nice-to-haves worth 20. It's deterministic, so the score is the same every time.",
      code: [{ file: "app/tools/job_tools.py", anchor: "def score_match(", focus: ["req_part =", "nice_part =", '"score":'] }] },
    search_resume: { text: "Retrieval, the R in RAG: the question is embedded by a local model (no Claude call), and Chroma returns the resume chunks closest in meaning.",
      code: [{ file: "app/services/vector_service.py", anchor: "def search_resume(", focus: ["similarity_search_with_relevance_scores("] },
             { file: "app/services/vector_service.py", anchor: "def embed_query(", focus: ["query_embed("] }] },
    search_jobs: { text: "Searches the job provider. Right now that's the bundled sample listings, ranked by how many words match the title and skills.",
      code: [{ file: "app/services/job_service.py", anchor: "def search(self, query", focus: ["score = "] }] },
    get_job_details: { text: "Looks one job up by id from the provider.", code: [{ file: "app/services/job_service.py", anchor: "def get(self, job_id", focus: [] }] },
    save_application: { text: "Writes a row to the applications table in SQLite. It only ran because a person approved it.",
      code: [{ file: "app/tools/application_tools.py", anchor: "def save_application(", focus: ["Application(", "db.add("] }] },
    list_applications: { text: "Reads this user's rows from the applications table in SQLite.", code: [{ file: "app/tools/application_tools.py", anchor: "def list_applications(", focus: ["select(Application)"] }] },
    get_interview_progress: { text: "Long-term memory: reads every past mock-interview score from SQLite, across all conversations, and averages them by skill.",
      code: [{ file: "app/tools/interview_tools.py", anchor: "def get_interview_progress(", focus: ["select(InterviewAnswer)", "weakest_skills"] }] },
  };
  const MODEL = "claude-sonnet-5-5";

  const HEAD = 70, ROW = 46, W = 720;

  // ---------- helpers ----------
  const clip = (s, n = 160) => (typeof s === "string" && s.length > n ? `${s.slice(0, n)}… (${s.length} chars)` : s);
  const clipDeep = (v, n) => Array.isArray(v) ? v.map((x) => clipDeep(x, n))
    : v && typeof v === "object" ? Object.fromEntries(Object.entries(v).map(([k, x]) => [k, clipDeep(x, n)]))
    : clip(v, n);
  const parse = (s) => { try { return JSON.parse(s); } catch { return s; } };
  const tokens = (u) => u ? { input_tokens: u.input_tokens, output_tokens: u.output_tokens } : undefined;
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  // ---------- trace -> steps ----------
  function buildSteps(run) {
    const steps = [];
    const add = (s) => steps.push(s);
    const h = run.history_count || 0;
    const tid = run.thread_id ? `${run.thread_id.slice(0, 8)}…` : "(new)";

    add({ from: "browser", to: "api", label: "POST /chat", kind: "HTTP request",
      where: "static/index.html → fetch('/chat')",
      title: "You click Send",
      text: "The page sends your message to the backend as JSON. The thread_id is your conversation's ticket number: send the same one again and the agent remembers the earlier messages.",
      payload: { method: "POST", url: "/chat", body: { message: clip(run.message, 140), thread_id: run.thread_id || null } },
      code: [{ file: "app/static/index.html", anchor: "async function sendMessage(text)", focus: ['api("/chat/stream"', "json: { message"] }] });

    add({ from: "api", to: "agent", label: "run_agent()", kind: "Python call",
      where: "api/routes.py → chat()",
      title: "FastAPI hands the message to the agent",
      text: "The /chat route checks the API key, creates a thread_id if there isn't one, starts a timer and calls run_agent() in a worker thread so the server stays responsive.",
      payload: `run_agent(\n  message="${clip(run.message, 60)}",\n  thread_id="${tid}"\n)`,
      code: [{ file: "app/api/routes.py", anchor: "@router.post(\"/chat\"", focus: ["_chat_setup(", "pending_approvals(", "run_in_threadpool(run_agent"] },
             { file: "app/api/routes.py", anchor: "def _own_thread(", focus: ["user_id != user"] }] });

    add({ from: "agent", to: "memory", label: "load thread", kind: "Python call",
      where: "agents/career_agent.py → agent.invoke(config={thread_id})",
      title: "The agent opens the conversation's notebook",
      text: "LangGraph's checkpointer looks up everything saved under this thread_id in data/checkpoints.db. That's how the agent remembers earlier turns, even after a restart, since Claude itself remembers nothing between requests.",
      payload: { checkpointer: "SqliteSaver", lookup: { thread_id: tid } },
      code: [{ file: "app/agents/career_agent.py", anchor: "def run_agent(", focus: ["config = {", "get_state(config)", "agent.invoke("] }] });

    add({ from: "memory", to: "agent", label: h ? `${h} earlier msgs` : "empty", kind: "Python return",
      where: "langgraph checkpointer",
      title: h ? `Memory returns ${h} earlier messages` : "Memory is empty: this is a new conversation",
      text: h ? "These earlier messages (your past questions, tool calls, tool results and replies) get sent to Claude along with your new message."
              : "Nothing saved yet, so Claude will only see the system prompt and your new message.",
      payload: { messages_in_memory: h, plus_new_message: 1 },
      code: [{ file: "app/agents/career_agent.py", anchor: "def get_checkpointer()", focus: ["SqliteSaver(", "sqlite3.connect("] },
             { file: "app/agents/career_agent.py", anchor: "def get_agent():", focus: ["checkpointer=get_checkpointer()"] }],
      lib: "Loading the history happens inside LangGraph. Your code only chooses where it's stored: the checkpointer passed to create_agent()." });

    let ctx = h + 1;
    const calls = {};
    let firstModelCall = true;
    let batchSize = 0;

    for (const e of run.trace || []) {
      if (e.kind === "ai") {
        add({ from: "agent", to: "claude", label: "POST /v1/messages", kind: "HTTP request",
          where: "langchain_anthropic ChatAnthropic (model node)",
          title: firstModelCall ? "The agent asks Claude what to do" : "The agent sends the tool results back to Claude",
          text: firstModelCall
            ? "Claude gets the system prompt, the conversation so far and a menu of tools. LangChain builds each menu item from a tool's name, arguments and docstring."
            : "The tool results were added to the conversation. Claude now decides again: call more tools, or answer.",
          payload: { method: "POST", url: "https://api.anthropic.com/v1/messages",
            body: { model: MODEL, system: "You are a career coach helping a candidate land a job. You have tools…",
              messages: `[${ctx} messages: ${h} from memory + ${ctx - h} from this turn]`,
              tools: TOOL_NAMES } },
          code: firstModelCall
            ? [{ file: "app/agents/career_agent.py", anchor: "def get_agent():", focus: ["create_agent(", "model=get_llm()", "tools=TOOLS", "system_prompt=SYSTEM_PROMPT"] },
               { file: "app/agents/career_agent.py", anchor: "SYSTEM_PROMPT = ", focus: [] },
               { file: "app/services/llm_service.py", anchor: "def get_llm()", focus: ["init_chat_model("] }]
            : [{ file: "app/agents/career_agent.py", anchor: "def get_agent():", focus: ["create_agent(", "tools=TOOLS"] },
               { file: "app/agents/career_agent.py", anchor: "TOOLS = [", focus: [] }],
          lib: firstModelCall
            ? "The HTTP request itself is sent by langchain-anthropic. Your code decides what goes in it: the model, the tools and the system prompt."
            : "LangGraph's agent loop appends each tool result to the conversation and calls the model node again. There's no code of yours here; this loop is what create_agent() gives you." });
        firstModelCall = false;

        if (e.tool_calls.length) {
          e.tool_calls.forEach((tc) => { calls[tc.id] = tc; });
          batchSize = e.tool_calls.length;
          const names = e.tool_calls.map((t) => t.name).join(" + ");
          add({ from: "claude", to: "agent", label: `tool_use: ${e.tool_calls.length > 1 ? `${e.tool_calls.length} tools` : names}`, kind: "HTTP response",
            where: "Claude's decision",
            title: e.tool_calls.length > 1 ? `Claude asks for ${e.tool_calls.length} tools at once` : `Claude asks for ${names}`,
            text: (e.tool_calls.length > 1
              ? `Claude didn't write an answer yet. It requested ${names} in one response, because neither depends on the other.`
              : `Claude didn't write an answer yet. It decided it needs ${names} and filled in the arguments itself.`)
              + " A tool_use response is what keeps the agent loop going.",
            payload: { stop_reason: "tool_use",
              content: e.tool_calls.map((tc) => ({ type: "tool_use", id: `${tc.id.slice(0, 12)}…`, name: tc.name, input: clipDeep(tc.args, 70) })),
              usage: tokens(e.usage) },
            code: [...new Set(e.tool_calls.map((t) => t.name))].filter((nm) => TOOL_SRC[nm]).map((nm) => ({ file: TOOL_SRC[nm], anchor: `def ${nm}(`, focus: ['"""'] })),
            lib: "Claude chose these tools by reading each tool's name, arguments and docstring (highlighted). The docstring works as the tool's instructions." });
        } else {
          add({ from: "claude", to: "agent", label: "text reply", kind: "HTTP response",
            where: "Claude's decision",
            title: "Claude writes the final answer",
            text: "No tool request this time, just text. A response with stop_reason end_turn is the signal that ends the agent loop.",
            payload: { stop_reason: "end_turn", content: [{ type: "text", text: clip(e.content, 260) }], usage: tokens(e.usage) },
            code: [{ file: "app/agents/career_agent.py", anchor: "SYSTEM_PROMPT = ", focus: ["small talk", "explain the score"] }],
            lib: "How Claude answers is guided by the system prompt. The lines that shape this reply are highlighted." });
        }
        ctx += 1;
      } else if (e.kind === "tool") {
        const tc = calls[e.tool_call_id] || { name: e.name, args: {} };
        const llm = LLM_TOOLS[e.name];
        add({ from: "agent", to: "tools", label: `${e.name}()`, kind: "Python call",
          where: `ToolNode → ${TOOL_FILE[e.name] || "app/tools/"}`,
          title: `The agent runs ${e.name}`,
          text: "LangChain's tool node finds the Python function by name and calls it with the arguments Claude chose."
            + (batchSize > 1 ? ` The ${batchSize} tools Claude asked for together run in parallel.` : ""),
          payload: `${e.name}(\n${Object.entries(clipDeep(tc.args, 70)).map(([k, v]) => `  ${k}=${JSON.stringify(v)}`).join(",\n")}\n)`,
          code: TOOL_SRC[e.name] ? [{ file: TOOL_SRC[e.name], anchor: `def ${e.name}(`, focus: [`def ${e.name}(`, "runtime.context"] }] : [],
          lib: "LangGraph's ToolNode looks up the function by the name Claude gave and calls it with Claude's arguments." });

        if (llm) {
          add({ from: "tools", to: "claude", label: "POST /v1/messages", kind: "HTTP request",
            where: "services/llm_service.py → extract()",
            title: "Inside the tool: a second, smaller Claude call",
            text: `This tool asks Claude to fill in a fixed form (${llm.schema}) instead of writing free text. That's structured output: the answer has to match the schema.`,
            payload: { method: "POST", url: "https://api.anthropic.com/v1/messages",
              body: { model: MODEL, messages: [{ role: "user", content: llm.prompt }], output_format: { type: "json_schema", schema: llm.schema } } },
            code: [{ file: TOOL_SRC[e.name], anchor: `def ${e.name}(`, focus: [`${llm.fn}(`] },
                   { file: "app/services/analysis_service.py", anchor: `def ${llm.fn}(`, focus: ["extract("] },
                   { file: "app/services/llm_service.py", anchor: "def extract(", focus: ["with_structured_output("] }] });
          add({ from: "claude", to: "tools", label: llm.schema, kind: "HTTP response",
            where: "Pydantic validates it",
            title: `Claude returns a ${llm.schema}`,
            text: "The JSON is checked against the Pydantic model, so the tool always hands back clean, predictable fields.",
            payload: clipDeep(parse(e.content), 80),
            code: [{ file: "app/schemas/request.py", anchor: `class ${llm.schema}(`, focus: [] }],
            lib: "Each Field description is sent to Claude as part of the schema, so the descriptions act as instructions for each field." });
        }

        add({ from: "tools", to: "agent", label: e.status === "error" ? "error" : "result", kind: "Python return",
          where: "ToolMessage",
          title: llm ? `${e.name} returns its result` : `${e.name} returns, with no Claude call`,
          text: llm ? "The result is wrapped in a ToolMessage and added to the conversation, ready for Claude's next decision."
                    : (PLAIN_TOOLS[e.name]?.text || "This tool runs plain Python, with no Claude call."),
          payload: clipDeep(parse(e.content), 80),
          code: llm ? [{ file: TOOL_SRC[e.name], anchor: `def ${e.name}(`, focus: ["return "] }]
                    : (PLAIN_TOOLS[e.name]?.code || [{ file: TOOL_SRC[e.name], anchor: `def ${e.name}(`, focus: ["return "] }]) });
        ctx += 1;
      }
    }

    if ((run.pending_approval || []).length) {
      const pa = run.pending_approval;
      add({ from: "agent", to: "memory", label: "interrupt: approval", kind: "Python call",
        where: "HumanInTheLoopMiddleware → LangGraph interrupt()",
        title: "The agent pauses for a person's approval",
        text: `Claude asked for ${pa.map((p) => p.name).join(", ")}, which needs approval. The run stops before the tool executes and the paused state is checkpointed. Nothing is saved until you approve; POST /chat/approve resumes from exactly this point, even from another request or hours later.`,
        payload: { pending_approval: pa.map((p) => ({ name: p.name, args: clipDeep(p.args, 70) })) },
        code: [{ file: "app/agents/career_agent.py", anchor: "APPROVAL_REQUIRED = ", focus: ["save_application"] },
               { file: "app/agents/career_agent.py", anchor: "def _middleware()", focus: ["HumanInTheLoopMiddleware("] },
               { file: "app/api/routes.py", anchor: '@router.post("/chat/approve"', focus: ["decisions = ", "run_agent, None"] }] });
    }
    const saved = (run.trace || []).length + 1;
    const after = run.history_after ?? h + saved;
    const summarized = after < h + saved;
    add({ from: "agent", to: "memory", label: summarized ? `summarized → ${after} msgs` : `save ${saved} msgs`, kind: "Python call",
      where: summarized ? "SummarizationMiddleware + langgraph checkpointer" : "langgraph checkpointer",
      title: summarized ? "The conversation got long, so older messages were summarized" : "The agent saves this turn to memory",
      text: summarized
        ? `Without trimming, this thread would now hold ${h + saved} messages. The stored history passed the summarize_at_tokens limit, so Claude wrote a summary of the older part. Memory now holds that summary plus the most recent messages: ${after} in total. Claude's input stays under a ceiling, however long the conversation runs. Writing the summary took one extra Claude call, which isn't shown as its own step.`
        : `Your message plus the ${saved - 1} messages from this turn are stored under the thread_id. The next message on this thread will start with ${after} messages of history.`,
      payload: { thread_id: tid, messages_before: h, messages_added: saved, messages_after: after, summarized },
      code: summarized
        ? [{ file: "app/agents/career_agent.py", anchor: "def _middleware()", focus: ["SummarizationMiddleware(", "trigger=(", "keep=("] },
           { file: "app/config.py", anchor: "# Context management", after: 12, focus: ["summarize_at_tokens", "keep_recent_messages"] }]
        : [{ file: "app/agents/career_agent.py", anchor: "def run_agent(", focus: ["agent.invoke("] }],
      lib: summarized
        ? "Summarization runs inside the agent loop, just before a Claude call. Your code only sets the thresholds."
        : "LangGraph saves to the checkpointer automatically after each step of the loop. You don't write any save code." });

    add({ from: "agent", to: "api", label: "return dict", kind: "Python return",
      where: "agents/career_agent.py → run_agent()",
      title: "run_agent returns the result",
      text: "It picks the final reply out of the conversation and lists the tools used and the full trace. That trace is what drives this animation.",
      payload: { reply: clip(run.reply, 120), tool_calls: (run.tool_calls || []).map((t) => t.name), history_count: h, trace: `[${(run.trace || []).length} events]` },
      code: [{ file: "app/agents/career_agent.py", anchor: "def _result(", focus: ["humans = ", "turn = messages", "return {"] },
             { file: "app/agents/career_agent.py", anchor: "def _trace(", focus: [] }] });

    add({ from: "api", to: "browser", label: "200 OK", kind: "HTTP response",
      where: "api/routes.py → ChatResponse",
      title: "The reply reaches your browser",
      text: `FastAPI validates the result against ChatResponse and sends it back. This turn took ${(run.duration_ms / 1000).toFixed(1)} s, mostly waiting on Claude.`,
      payload: { status: 200, duration_ms: run.duration_ms,
        body: { reply: clip(run.reply, 120), thread_id: run.thread_id, tool_calls: (run.tool_calls || []).map((t) => t.name), trace: `[${(run.trace || []).length} events]` } },
      code: [{ file: "app/api/routes.py", anchor: "@router.post(\"/chat\"", focus: ["return ChatResponse(", "duration_ms="] },
             { file: "app/schemas/request.py", anchor: "class ChatResponse(", focus: [] },
             { file: "app/static/index.html", anchor: "async function sendMessage(text)", focus: ['ev.type === "token"', 'ev.type === "done"', "approvalCard("] }] });

    return steps;
  }

  // ---------- source snippets ----------
  const SRC = {};
  const getSource = (file) => (SRC[file] ||= fetch(`/source/${file}`).then((r) => (r.ok ? r.text() : Promise.reject(r.status))).then((t) => t.split("\n")));

  // Cut out the block that starts at `anchor`: a decorated def/class, a JS function,
  // or a triple-quoted string. Stops when indentation returns to the anchor's level.
  function extract(lines, ref) {
    let i = lines.findIndex((l) => l.includes(ref.anchor));
    if (i < 0) return null;
    while (i > 0 && lines[i - 1].trim().startsWith("@")) i--;
    let start = Math.max(0, i - (ref.before || 0));
    let first = lines.findIndex((l, k) => k >= i && l.includes(ref.anchor));
    while (lines[first].trim().startsWith("@") && first + 1 < lines.length) first++;
    const indent = (l) => l.length - l.trimStart().length;
    const base = indent(lines[first]);
    let end = first;
    if ((lines[first].match(/"""/g) || []).length === 1) {
      while (end + 1 < lines.length && !lines[++end].includes('"""'));
    } else if (/[\[({:]\s*$/.test(lines[first]) || /^\s*(async\s+)?(def|class|function)\b/.test(lines[first]) || /\($/.test(lines[first].trim())) {
      for (let k = first + 1; k < lines.length; k++) {
        const l = lines[k];
        if (!l.trim()) continue;
        if (indent(l) <= base) { if (/^\s*[\]})]/.test(l) || /^\s*\)\s*(->.*)?:\s*$/.test(l)) { end = k; continue; } break; }
        end = k;
      }
    }
    if (ref.after) end = Math.min(lines.length - 1, Math.max(end, first + ref.after));
    if (end - start > 44) end = start + 44;
    return { start, end, lines: lines.slice(start, end + 1) };
  }

  const PY_KW = /\b(def|class|return|if|else|elif|for|in|not|and|or|import|from|as|with|async|await|lambda|None|True|False|const|let|function|try|catch|finally|throw|new)\b/;
  function highlight(line) {
    const re = /("""[^]*?"""|"""[^]*$|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|`(?:\\.|[^`\\])*`|#.*$|\/\/.*$|@\w+|\b\d+\b|\b[A-Za-z_]\w*\b)/g;
    let out = "", last = 0, m;
    while ((m = re.exec(line))) {
      out += esc(line.slice(last, m.index));
      const t = m[0];
      let cls = "";
      if (/^["'`]/.test(t)) cls = "s";
      else if (t.startsWith("#") || t.startsWith("//")) cls = "c";
      else if (t.startsWith("@")) cls = "d";
      else if (/^\d+$/.test(t)) cls = "n";
      else if (PY_KW.test(t) && t.match(PY_KW)[0] === t) cls = "k";
      out += cls ? `<span class="hl-${cls}">${esc(t)}</span>` : esc(t);
      last = m.index + t.length;
    }
    return out + esc(line.slice(last));
  }

  async function renderCode(s, k) {
    const box = $("wf-code");
    if (!box || !s.code) return;
    const parts = await Promise.all(s.code.map(async (ref) => {
      try {
        const snip = extract(await getSource(ref.file), ref);
        if (!snip) return `<div class="code-err">Couldn't find <code>${esc(ref.anchor)}</code> in ${esc(ref.file)}.</div>`;
        const focus = ref.focus || [];
        const rows = snip.lines.map((l, j) => {
          const on = focus.some((f) => l.includes(f));
          return `<div class="ln${on ? " on" : ""}"><span class="no">${snip.start + j + 1}</span><span class="tx">${highlight(l) || " "}</span></div>`;
        }).join("");
        return `<div class="code-file"><span>${esc(ref.file)}</span><span>lines ${snip.start + 1}–${snip.end + 1}</span></div><div class="code">${rows}</div>`;
      } catch {
        return `<div class="code-err">Couldn't load ${esc(ref.file)}. Is the server running?</div>`;
      }
    }));
    if (cur !== k) return; // user moved on while loading
    box.innerHTML = (s.lib ? `<p class="lib-note">${esc(s.lib)}</p>` : "") + parts.join("");
    box.querySelector(".ln.on")?.scrollIntoView({ block: "nearest" });
  }

  // ---------- rendering ----------
  const $ = (id) => document.getElementById(id);
  const svg = $("wf-svg"), scroller = $("wf-scroll");
  let steps = [], cur = -1, timer = null, playing = false, anim = null;

  function header() {
    return LANES.map((l) => {
      const x = LANE_X[l.id];
      return `<g class="wf-lane tone-${l.tone}" data-lane="${l.id}">
        <rect x="${x - 54}" y="8" width="108" height="46" rx="8"/>
        <text class="wf-ln" x="${x}" y="27" text-anchor="middle">${l.name}</text>
        <text class="wf-ls" x="${x}" y="44" text-anchor="middle">${l.sub}</text></g>`;
    }).join("");
  }

  function rowSvg(s, k, active) {
    const y = HEAD + 26 + k * ROW, x1 = LANE_X[s.from], x2 = LANE_X[s.to];
    const dir = x2 > x1 ? 1 : -1, mid = (x1 + x2) / 2;
    const dashed = s.kind.includes("return") || s.kind.includes("response");
    return `<g class="wf-row ${active ? "active" : ""} tone-${TONE[s.from]}" data-k="${k}">
      <rect class="wf-hit" x="0" y="${y - 30}" width="${W}" height="${ROW}"/>
      <text class="wf-num" x="8" y="${y + 4}">${k + 1}</text>
      <line class="wf-arrow ${dashed ? "dashed" : ""}" x1="${x1 + dir * 4}" y1="${y}" x2="${x2 - dir * 8}" y2="${y}" marker-end="url(#wf-ah)"/>
      <text class="wf-lbl" x="${mid}" y="${y - 8}" text-anchor="middle">${esc(s.label)}</text></g>`;
  }

  function draw(k, animate) {
    cancelAnimationFrame(anim);
    const height = HEAD + 26 + Math.max(steps.length, 1) * ROW;
    svg.setAttribute("viewBox", `0 0 ${W} ${height}`);
    const life = LANES.map((l) => `<line class="wf-life" x1="${LANE_X[l.id]}" y1="54" x2="${LANE_X[l.id]}" y2="${height - 6}"/>`).join("");
    const ghost = steps.map((s, i) => i > k ? `<g class="wf-ghost">${rowSvg(s, i, false)}</g>` : "").join("");
    const rows = steps.slice(0, k + 1).map((s, i) => rowSvg(s, i, i === k)).join("");
    svg.innerHTML = `<defs><marker id="wf-ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M2 1L8 5L2 9" fill="none" stroke="context-stroke" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></marker></defs>
      ${life}${ghost}${rows}${header()}<circle id="wf-packet" r="7" class="wf-packet" cx="-20" cy="-20"/>`;

    svg.querySelectorAll(".wf-row").forEach((g) => g.addEventListener("click", () => { stop(); go(+g.dataset.k, false); }));
    if (k < 0) { detail(null); return; }
    const s = steps[k];
    svg.querySelectorAll(".wf-lane").forEach((g) => g.classList.toggle("on", g.dataset.lane === s.from || g.dataset.lane === s.to));
    detail(s, k);

    const y = HEAD + 26 + k * ROW;
    const rowTop = y - 40, rowBottom = y + 20;
    const scale = svg.getBoundingClientRect().width / W || 1;
    if (rowBottom * scale > scroller.scrollTop + scroller.clientHeight || rowTop * scale < scroller.scrollTop) {
      scroller.scrollTo({ top: Math.max(0, rowTop * scale - scroller.clientHeight / 3), behavior: "smooth" });
    }

    if (!animate || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const row = svg.querySelector(`.wf-row[data-k="${k}"]`);
    row.classList.add("drawing");
    const p = svg.getElementById("wf-packet");
    p.setAttribute("class", `wf-packet tone-${TONE[s.from]}`);
    const x1 = LANE_X[s.from], x2 = LANE_X[s.to], dur = 650 / speed();
    const t0 = performance.now();
    const tick = (t) => {
      const f = Math.min(1, (t - t0) / dur), e = f < 0.5 ? 2 * f * f : 1 - Math.pow(-2 * f + 2, 2) / 2;
      p.setAttribute("cx", x1 + (x2 - x1) * e); p.setAttribute("cy", y);
      if (f < 1) anim = requestAnimationFrame(tick);
      else { p.setAttribute("cx", -20); row.classList.remove("drawing"); }
    };
    anim = requestAnimationFrame(tick);
  }

  function detail(s, k) {
    const box = $("wf-detail");
    if (!s) { box.innerHTML = `<p class="wf-hint">Press <b>Play</b> or <b>Next</b> to send the message through the system.</p>`; return; }
    const from = LANES.find((l) => l.id === s.from), to = LANES.find((l) => l.id === s.to);
    const pay = typeof s.payload === "string" ? s.payload : JSON.stringify(s.payload, null, 2);
    box.innerHTML = `
      <div class="wf-meta"><span>Step ${k + 1} of ${steps.length}</span><span class="wf-kind k-${s.kind.split(" ")[1]}">${s.kind}</span></div>
      <div class="wf-route"><span class="tag tone-${from.tone}">${from.name}</span><span class="wf-to">→</span><span class="tag tone-${to.tone}">${to.name}</span></div>
      <h3>${esc(s.title)}</h3>
      <p>${esc(s.text)}</p>
      <div class="wf-where">${esc(s.where)}</div>
      <div class="wf-sec">Code that runs</div>
      <div id="wf-code" class="wf-codebox"><p class="wf-hint">Loading source…</p></div>
      <div class="wf-sec">Data at this step</div>
      <pre>${esc(pay)}</pre>`;
    renderCode(s, k);
  }

  const speed = () => +$("wf-speed").value || 1;
  function go(k, animate = true) {
    cur = Math.max(-1, Math.min(steps.length - 1, k));
    draw(cur, animate);
    $("wf-prev").disabled = cur < 0;
    $("wf-next").disabled = cur >= steps.length - 1;
    $("wf-progress").textContent = steps.length ? `${Math.max(cur + 1, 0)} / ${steps.length}` : "";
  }
  function stop() { playing = false; clearTimeout(timer); $("wf-play").textContent = "▶ Play"; }
  function play() {
    if (cur >= steps.length - 1) go(-1, false);
    playing = true; $("wf-play").textContent = "❚❚ Pause";
    const tick = () => {
      if (!playing) return;
      if (cur >= steps.length - 1) { stop(); return; }
      go(cur + 1);
      timer = setTimeout(tick, 1900 / speed());
    };
    tick();
  }

  $("wf-play").addEventListener("click", () => (playing ? stop() : play()));
  $("wf-next").addEventListener("click", () => { stop(); go(cur + 1); });
  $("wf-prev").addEventListener("click", () => { stop(); go(cur - 1, false); });
  $("wf-restart").addEventListener("click", () => { stop(); go(-1, false); });
  document.addEventListener("keydown", (e) => {
    if (e.target.closest("input, textarea, select")) return;
    if (e.key === "ArrowRight") { stop(); go(cur + 1); }
    if (e.key === "ArrowLeft") { stop(); go(cur - 1, false); }
    if (e.key === " " && steps.length) { e.preventDefault(); playing ? stop() : play(); }
  });

  // ---------- scenarios ----------
  let recorded = null, liveThread = null;
  const SCEN_NOTE = {
    hi: "Small talk. Claude decides no tools are needed.",
    match: "Resume + job post. Claude calls two tools in parallel, then the scorer, then answers.",
    followup: "Same thread as the match. Memory supplies the context, so no tools are needed.",
    live: "Send your own message to the real agent and watch exactly what it did.",
  };

  function load(run) {
    stop();
    steps = buildSteps(run);
    $("wf-msg").textContent = clip(run.message, 220);
    const t = run.trace || [];
    const n = (k, word) => `${k} ${word}${k === 1 ? "" : "s"}`;
    $("wf-summary").textContent = [
      n(steps.length, "step"),
      n(t.filter((e) => e.kind === "tool").length, "tool call"),
      n(t.filter((e) => e.kind === "ai").length + t.filter((e) => LLM_TOOLS[e.name]).length, "Claude API call"),
      `${(run.duration_ms / 1000).toFixed(1)} s`,
    ].join(" · ");
    go(-1, false);
  }

  function pick(name) {
    document.querySelectorAll("[data-scen]").forEach((b) => b.classList.toggle("on", b.dataset.scen === name));
    $("wf-note").textContent = SCEN_NOTE[name];
    $("wf-live-form").hidden = name !== "live";
    if (name === "live") { steps = []; $("wf-msg").textContent = "—"; $("wf-summary").textContent = ""; go(-1, false); $("wf-input").focus(); return; }
    if (recorded) { load(recorded[name]); play(); }
  }
  document.querySelectorAll("[data-scen]").forEach((b) => b.addEventListener("click", () => pick(b.dataset.scen)));

  // Live mode signs in the same way the test console does, sharing its token, so
  // it can see the resume you uploaded there.
  async function liveToken() {
    let t = null;
    try { t = localStorage.getItem("career_token"); } catch {}
    if (t && (await fetch("/me", { headers: { Authorization: `Bearer ${t}` } })).ok) return t;
    const d = await (await fetch("/users", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: "Guest" }) })).json();
    try { localStorage.setItem("career_token", d.token); } catch {}
    return d.token;
  }

  $("wf-live-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const message = $("wf-input").value.trim();
    const err = $("wf-live-err");
    if (!message) { err.textContent = "Type a message first."; return; }
    err.textContent = "";
    const btn = $("wf-send"); btn.disabled = true; btn.textContent = "Agent is working…";
    try {
      const r = await fetch("/chat", { method: "POST",
        headers: { "Content-Type": "application/json", Authorization: `Bearer ${await liveToken()}` },
        body: JSON.stringify({ message, thread_id: $("wf-keep").checked ? liveThread : null }) });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(typeof d.detail === "string" ? d.detail : `HTTP ${r.status}`);
      liveThread = d.thread_id;
      $("wf-thread").textContent = liveThread.slice(0, 8);
      load({ message, ...d });
      play();
    } catch (ex) {
      err.textContent = `Couldn't reach the agent: ${ex.message}`;
    } finally {
      btn.disabled = false; btn.textContent = "Send and animate";
    }
  });
  $("wf-input").addEventListener("input", () => { $("wf-live-err").textContent = ""; });

  go(-1, false);
  fetch("/static/recorded-traces.json").then((r) => r.json()).then((d) => { recorded = d; pick("match"); stop(); go(-1, false); })
    .catch((err) => { console.error(err); $("wf-note").textContent = "Couldn't load the recorded examples. Use Your own message instead."; });
})();
