"""
Debate Coach Agent — core LangGraph implementation.

Workflow type: ITERATIVE
    research -> collect_argument -> judge -> (challenge -> loop back) ... -> coach

The user argues a position. A Judge scores the argument with structured output.
If the score is below the threshold, a Challenger fires back the strongest
counterargument and the graph loops back to collect a rebuttal. Once the user
passes (or the max number of rounds is reached) a Coach gives a final debrief.

This single module is imported by both `agent.ipynb` and `app.py` so the graph
logic lives in exactly one place.
"""

from __future__ import annotations

import os
from typing import List, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

load_dotenv()

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
# Which LLM backend to use: "groq" (free + fast, recommended), "openai", or "google".
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
PASS_THRESHOLD = 7        # score (out of 10) needed to "win" the debate
MAX_ROUNDS = 4            # safety stop so the loop always terminates

# Per-provider default models + the env var holding that provider's API key.
_PROVIDERS = {
    "groq": {"model_env": "GROQ_MODEL", "default_model": "llama-3.3-70b-versatile",
             "key_env": "GROQ_API_KEY"},
    "openai": {"model_env": "OPENAI_MODEL", "default_model": "gpt-4o-mini",
               "key_env": "OPENAI_API_KEY"},
    "google": {"model_env": "GOOGLE_MODEL", "default_model": "gemini-1.5-flash",
               "key_env": "GOOGLE_API_KEY"},
    "gemini": {"model_env": "GOOGLE_MODEL", "default_model": "gemini-1.5-flash",
               "key_env": "GOOGLE_API_KEY"},
}


def get_provider_info():
    """Return (provider_name, has_key, key_env_var) for the configured backend."""
    provider = LLM_PROVIDER if LLM_PROVIDER in _PROVIDERS else "openai"
    key_env = _PROVIDERS[provider]["key_env"]
    return provider, bool(os.getenv(key_env)), key_env


# --------------------------------------------------------------------------- #
# 1. Structured output schemas (Pydantic) — used with `with_structured_output`
# --------------------------------------------------------------------------- #
class ResearchBrief(BaseModel):
    """Researcher node output: a balanced brief on the debate topic."""

    arguments_for: List[str] = Field(
        description="Strongest current arguments SUPPORTING the topic statement."
    )
    arguments_against: List[str] = Field(
        description="Strongest current arguments OPPOSING the topic statement."
    )
    suggested_position: str = Field(
        description="Which side the user should defend: 'for' or 'against'."
    )
    summary: str = Field(description="A short neutral summary of the debate landscape.")


class ArgumentScore(BaseModel):
    """Judge node output: a structured evaluation of the user's argument."""

    score: int = Field(description="Overall quality score from 0 to 10.", ge=0, le=10)
    logic: int = Field(description="Logical coherence score 0-10.", ge=0, le=10)
    evidence: int = Field(description="Use of evidence/examples score 0-10.", ge=0, le=10)
    clarity: int = Field(description="Clarity and persuasiveness score 0-10.", ge=0, le=10)
    strengths: List[str] = Field(description="What the argument did well.")
    weaknesses: List[str] = Field(description="Concrete weaknesses to improve.")
    feedback: str = Field(description="One short paragraph of actionable feedback.")


class ChallengerResponse(BaseModel):
    """Challenger node output: the strongest rebuttal to the user's argument."""

    counterargument: str = Field(description="The strongest counterargument, 2-4 sentences.")
    rebuttal_hint: str = Field(description="A hint on how the user could counter this.")


class CoachDebrief(BaseModel):
    """Coach node output: the final debrief for the user."""

    verdict: str = Field(description="Short verdict on the debater's performance.")
    summary: str = Field(description="Summary of how the debate went.")
    tips: List[str] = Field(description="3-5 concrete tips to argue better next time.")


# --------------------------------------------------------------------------- #
# 2. State (TypedDict)
# --------------------------------------------------------------------------- #
class DebateState(TypedDict, total=False):
    topic: str                      # the debate statement
    position: str                   # stance the user must defend ("for"/"against")
    research: str                   # neutral research summary
    arguments_for: List[str]        # researched supporting points
    arguments_against: List[str]    # researched opposing points
    sources: List[str]              # web search source snippets

    round_number: int               # current debate round (1-indexed)
    threshold: int                  # passing score
    max_rounds: int                 # hard stop for the loop

    user_argument: str              # the latest argument from the user
    history: List[dict]             # full transcript of rounds

    last_score: int                 # most recent overall score
    judge_feedback: dict            # latest ArgumentScore as dict
    challenger_response: dict       # latest ChallengerResponse as dict
    passed: bool                    # did the user reach the threshold?

    coach_debrief: dict             # final CoachDebrief as dict


# --------------------------------------------------------------------------- #
# 3. Tool — web search (real "tool use" requirement)
# --------------------------------------------------------------------------- #
@tool
def web_search(query: str) -> str:
    """Search the web for current arguments and evidence about a debate topic.

    Tries Tavily first (if TAVILY_API_KEY is set) and falls back to the free
    DuckDuckGo search. Returns a concatenated string of result snippets.
    """
    # --- Try Tavily (best quality) -------------------------------------- #
    tavily_key = os.getenv("TAVILY_API_KEY")
    if tavily_key:
        try:
            from tavily import TavilyClient

            client = TavilyClient(api_key=tavily_key)
            resp = client.search(query=query, max_results=5, search_depth="basic")
            results = resp.get("results", [])
            if results:
                return "\n\n".join(
                    f"- {r.get('title', '')}: {r.get('content', '')}" for r in results
                )
        except Exception as exc:  # noqa: BLE001
            print(f"[web_search] Tavily failed, falling back: {exc}")

    # --- Fallback: free DuckDuckGo (no API key) ------------------------- #
    try:
        from ddgs import DDGS

        with DDGS() as ddgs:
            hits = list(ddgs.text(query, max_results=5))
        if hits:
            return "\n\n".join(
                f"- {h.get('title', '')}: {h.get('body', '')}" for h in hits
            )
    except Exception as exc:  # noqa: BLE001
        print(f"[web_search] DuckDuckGo failed: {exc}")

    return (
        "No live web results were available. Rely on general knowledge to outline "
        "the strongest arguments on both sides of the topic."
    )


# --------------------------------------------------------------------------- #
# 4. LLM helpers
# --------------------------------------------------------------------------- #
def _get_llm(temperature: float = 0.3):
    """Build the chat model for the configured provider.

    Set LLM_PROVIDER in your .env to "groq" (recommended, free + fast),
    "openai", or "google". Each provider reads its own model + API key env vars.
    """
    provider = LLM_PROVIDER if LLM_PROVIDER in _PROVIDERS else "openai"
    cfg = _PROVIDERS[provider]
    model = os.getenv(cfg["model_env"], cfg["default_model"])

    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, temperature=temperature)
    if provider in ("google", "gemini"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, temperature=temperature)

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=model, temperature=temperature)


# --------------------------------------------------------------------------- #
# 5. Nodes
# --------------------------------------------------------------------------- #
def researcher_node(state: DebateState) -> dict:
    """Research the topic with web search, then build a structured brief."""
    topic = state["topic"]

    # ---- Tool use: pull current arguments from the web ----------------- #
    raw = web_search.invoke({"query": f"arguments for and against: {topic}"})
    sources = [line.strip() for line in raw.split("\n\n") if line.strip()]

    # ---- Structured output: turn raw results into a balanced brief ----- #
    llm = _get_llm(temperature=0.2).with_structured_output(ResearchBrief)
    brief: ResearchBrief = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a neutral debate researcher. Using the provided web "
                    "search results and your knowledge, produce a balanced brief "
                    "with the strongest arguments on BOTH sides of the topic."
                )
            ),
            HumanMessage(
                content=(
                    f"Debate topic: {topic}\n\n"
                    f"Web search results:\n{raw}\n\n"
                    "Suggest which side the user should defend to get good practice."
                )
            ),
        ]
    )

    # The user defends whichever side was assigned (unless one was preset).
    position = state.get("position") or brief.suggested_position

    return {
        "research": brief.summary,
        "arguments_for": brief.arguments_for,
        "arguments_against": brief.arguments_against,
        "sources": sources,
        "position": position,
        "round_number": 0,
        "threshold": state.get("threshold", PASS_THRESHOLD),
        "max_rounds": state.get("max_rounds", MAX_ROUNDS),
        "history": [],
        "passed": False,
    }


def collect_argument_node(state: DebateState) -> dict:
    """Human-in-the-loop: pause and wait for the user's argument/rebuttal.

    Uses LangGraph `interrupt()` so the run pauses and persists (via MemorySaver)
    until the Streamlit app resumes it with `Command(resume=<text>)`.
    """
    challenger = state.get("challenger_response")
    payload = {
        "phase": "rebuttal" if challenger else "opening",
        "round_number": state.get("round_number", 0) + 1,
        "position": state.get("position"),
        "topic": state.get("topic"),
        "challenger_response": challenger,
    }
    # Execution pauses here. The value passed to Command(resume=...) becomes
    # the return value of interrupt().
    user_text = interrupt(payload)
    return {"user_argument": user_text}


def judge_node(state: DebateState) -> dict:
    """Score the user's argument with structured Pydantic output."""
    llm = _get_llm(temperature=0.1).with_structured_output(ArgumentScore)
    result: ArgumentScore = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a strict but fair debate judge. Score the argument on "
                    "logic, evidence, and clarity. Be rigorous: only well-reasoned, "
                    "evidence-backed, clearly stated arguments should score 7+."
                )
            ),
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\n"
                    f"User is defending the '{state['position']}' side.\n"
                    f"Reference arguments FOR: {state.get('arguments_for')}\n"
                    f"Reference arguments AGAINST: {state.get('arguments_against')}\n\n"
                    f"User's argument:\n{state['user_argument']}"
                )
            ),
        ]
    )

    round_number = state.get("round_number", 0) + 1
    threshold = state.get("threshold", PASS_THRESHOLD)
    passed = result.score >= threshold

    history = list(state.get("history", []))
    history.append(
        {
            "round": round_number,
            "argument": state["user_argument"],
            "score": result.score,
            "feedback": result.feedback,
            "strengths": result.strengths,
            "weaknesses": result.weaknesses,
            "logic": result.logic,
            "evidence": result.evidence,
            "clarity": result.clarity,
        }
    )

    return {
        "round_number": round_number,
        "last_score": result.score,
        "judge_feedback": result.model_dump(),
        "passed": passed,
        "history": history,
    }


def challenger_node(state: DebateState) -> dict:
    """Fire back the strongest counterargument to push the user to improve."""
    llm = _get_llm(temperature=0.6).with_structured_output(ChallengerResponse)
    opposing = (
        state.get("arguments_against")
        if state.get("position") == "for"
        else state.get("arguments_for")
    )
    result: ChallengerResponse = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a sharp debate opponent. Attack the user's argument with "
                    "the single strongest counterargument. Be tough but fair, then give "
                    "a subtle hint on how they might rebut you."
                )
            ),
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\n"
                    f"User defends the '{state['position']}' side.\n"
                    f"Opposing reference points: {opposing}\n\n"
                    f"User's latest argument:\n{state['user_argument']}\n\n"
                    f"Judge's noted weaknesses: {state.get('judge_feedback', {}).get('weaknesses')}"
                )
            ),
        ]
    )
    return {"challenger_response": result.model_dump()}


def coach_node(state: DebateState) -> dict:
    """Final debrief once the user passes or the rounds run out."""
    llm = _get_llm(temperature=0.4).with_structured_output(CoachDebrief)
    result: CoachDebrief = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are an encouraging debate coach. Give a final debrief of the "
                    "user's performance across all rounds with concrete, actionable tips."
                )
            ),
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\n"
                    f"Position defended: {state['position']}\n"
                    f"Passed: {state.get('passed')}\n"
                    f"Final score: {state.get('last_score')}\n"
                    f"Round transcript: {state.get('history')}"
                )
            ),
        ]
    )
    return {"coach_debrief": result.model_dump()}


# --------------------------------------------------------------------------- #
# 6. Conditional edge — the routing decision
# --------------------------------------------------------------------------- #
def route_after_judge(state: DebateState) -> str:
    """If the user passed OR ran out of rounds -> coach. Otherwise -> challenger."""
    if state.get("passed") or state.get("round_number", 0) >= state.get(
        "max_rounds", MAX_ROUNDS
    ):
        return "coach"
    return "challenger"


# --------------------------------------------------------------------------- #
# 7. Build the graph
# --------------------------------------------------------------------------- #
def build_graph(checkpointer: Optional[MemorySaver] = None):
    """Compile the Debate Coach graph. Pass a MemorySaver for persistence."""
    builder = StateGraph(DebateState)

    builder.add_node("researcher", researcher_node)
    builder.add_node("collect_argument", collect_argument_node)
    builder.add_node("judge", judge_node)
    builder.add_node("challenger", challenger_node)
    builder.add_node("coach", coach_node)

    builder.add_edge(START, "researcher")
    builder.add_edge("researcher", "collect_argument")
    builder.add_edge("collect_argument", "judge")

    # Conditional edge: pass -> coach, otherwise -> challenger
    builder.add_conditional_edges(
        "judge",
        route_after_judge,
        {"coach": "coach", "challenger": "challenger"},
    )

    # The loop: after the challenger fires back, collect another argument.
    builder.add_edge("challenger", "collect_argument")
    builder.add_edge("coach", END)

    if checkpointer is None:
        checkpointer = MemorySaver()

    return builder.compile(checkpointer=checkpointer)


# Convenience singleton for simple imports.
def get_compiled_graph():
    """Return a freshly compiled graph backed by an in-memory checkpointer."""
    return build_graph(MemorySaver())


if __name__ == "__main__":
    # Tiny smoke test of the graph wiring (does not call the LLM).
    g = get_compiled_graph()
    print("Graph compiled with nodes:", list(g.get_graph().nodes.keys()))
    print(g.get_graph().draw_mermaid())
