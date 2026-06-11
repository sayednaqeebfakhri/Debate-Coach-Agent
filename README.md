# Debate Coach Agent (LangGraph)

An AI agent that trains you to argue **any** topic by challenging your reasoning and
**iterating** until you can defend your position well.

You pick a topic, the agent researches both sides with live web search and assigns you a
position. You make your argument; a **Judge** scores it on logic, evidence, and clarity; a
**Challenger** fires back the strongest counterargument; and the graph **loops** back for
your rebuttal until your argument is strong enough — then a **Coach** gives you a final
debrief.

---

## 🧭 Workflow type: **ITERATIVE**

```
research → collect argument → judge → (challenge → loop back) … → coach
```

The graph repeats the `argue → judge → challenge` cycle, retrying until the quality score
passes the threshold (or the maximum number of rounds is reached).

See the full diagram in [`flowchart/debate_coach_flowchart.png`](flowchart/debate_coach_flowchart.png).

---

## ✅ LangGraph features used

| Requirement | How it's met | Code |
|---|---|---|
| **Workflow type** | Iterative: argue → judge → challenge → retry until quality passes | `route_after_judge` + `challenger → collect_argument` loop |
| **TypedDict state** | Stores topic, position, argument history, score, round number, research | `DebateState` |
| **3+ meaningful nodes** | `researcher`, `judge`, `challenger`, `coach` (+ `collect_argument`) | `debate_agent.py` |
| **Conditional edges** | `score ≥ threshold` (or rounds exhausted) → `coach`, else → `challenger` | `add_conditional_edges("judge", ...)` |
| **A loop** | Retries until the argument is good enough | `challenger → collect_argument → judge` |
| **Tool use** | Web search to pull real current arguments on the topic | `@tool web_search` (Tavily → DuckDuckGo) |
| **Memory / Persistence** | `MemorySaver` + `thread_id` to resume a debate session | `build_graph(MemorySaver())` |
| **Structured output** | Pydantic `ArgumentScore(score, feedback, strengths, weaknesses, …)` | `with_structured_output(...)` |
| **Streamlit UI** | Chat-style interface showing rounds, scores, and coach feedback | `app.py` |

---

## 🗂️ Project structure

```
Debate Coach Agent/
├── README.md                  # this file
├── agent.ipynb                # notebook (run cells + draw_mermaid_png visualization)
├── app.py                     # Streamlit interface  (streamlit run app.py)
├── debate_agent.py            # core LangGraph agent (state, nodes, tools, graph)
├── requirements.txt           # all Python dependencies
├── .env.example               # template for environment variables
├── flowchart/
│   ├── debate_coach_flowchart.png   # flow diagram (nodes, edges, decision, workflow label)
│   ├── debate_coach_flowchart.mmd   # mermaid source
│   └── generate_flowchart.py        # regenerates the PNG
└── slides/
    └── Debate_Coach_Agent.pptx      # presentation slides
```

---

## ⚙️ Setup

1. **Install dependencies** (Python 3.10+):

   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables.** Copy the template and add your key:

   ```bash
   cp .env.example .env      # Windows PowerShell: copy .env.example .env
   ```

   You can run the agent on any of three LLM backends — pick one with `LLM_PROVIDER`:

   **Option A — Groq (recommended: FREE + very fast):**

   ```env
   LLM_PROVIDER=groq
   GROQ_API_KEY=gsk_...your-free-key...
   GROQ_MODEL=llama-3.3-70b-versatile
   ```

   Get a free key at <https://console.groq.com/keys>.

   **Option B — Google Gemini (free tier):**

   ```env
   LLM_PROVIDER=google
   GOOGLE_API_KEY=...your-key...
   GOOGLE_MODEL=gemini-1.5-flash
   ```

   Get a free key at <https://aistudio.google.com/app/apikey>.

   **Option C — OpenAI (requires paid billing/quota):**

   ```env
   LLM_PROVIDER=openai
   OPENAI_API_KEY=sk-...your-key...
   OPENAI_MODEL=gpt-4o-mini
   ```

   > If you leave `TAVILY_API_KEY` blank, the agent automatically falls back to free
   > DuckDuckGo web search — no key needed.
   >
   > **Note:** the OpenAI free credits often show `insufficient_quota` (HTTP 429). If you
   > hit that, just switch `LLM_PROVIDER` to `groq` — it's free and faster.

---

## ▶️ How to run the app

```bash
streamlit run app.py
```

Then in the browser:

1. Enter a debate **topic** in the sidebar (e.g. *"AI will eliminate more jobs than it creates"*).
2. Optionally pick a side, or let the agent assign you one.
3. Click **Start debate** — the agent researches the topic and assigns your position.
4. Type your **opening argument** in the chat box.
5. Read the **Judge's** score and the **Challenger's** counterargument, then **rebut**.
6. Keep going until you pass — the **Coach** gives a final debrief.

---

## 📓 Running the notebook

```bash
jupyter notebook agent.ipynb
```

The notebook inspects the state/schemas, calls the `web_search` tool live, builds the
graph, renders it with **`draw_mermaid_png()`**, and runs a full scripted debate.
The live-debate cells require a configured LLM key (Groq / Gemini / OpenAI); without one
they self-skip so the notebook still executes cleanly. Add your key and re-run to see the
real debate output.

---

## 🔁 Regenerate the flowchart (optional)

```bash
python flowchart/generate_flowchart.py
```

---

## 🧠 How the graph works (under the hood)

- **`researcher`** — calls the `web_search` tool, then uses `with_structured_output(ResearchBrief)`
  to build a balanced brief and assign your position.
- **`collect_argument`** — calls LangGraph's `interrupt()` to pause the run and wait for your
  argument. The Streamlit app resumes it with `Command(resume=<your text>)`.
- **`judge`** — scores your argument with `with_structured_output(ArgumentScore)` and records
  the round in `history`.
- **`route_after_judge`** (conditional edge) — if you passed **or** ran out of rounds → `coach`,
  otherwise → `challenger`.
- **`challenger`** — produces the strongest counterargument, then the graph **loops** back to
  `collect_argument` for your rebuttal.
- **`coach`** — gives the final debrief with concrete tips.

Everything is checkpointed by a `MemorySaver` keyed on a `thread_id`, so a debate session is
fully persistent and resumable.
