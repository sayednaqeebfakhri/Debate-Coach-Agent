"""
Debate Coach Agent — Streamlit interface.

Run with:
    streamlit run app.py

A chat-style UI on top of the LangGraph agent in `debate_agent.py`. It uses the
graph's `interrupt()` / `Command(resume=...)` human-in-the-loop pattern so the
debate pauses for the user, and a MemorySaver + thread_id keeps the whole
session persistent and resumable.
"""

import os
import uuid

import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

from debate_agent import (
    MAX_ROUNDS,
    PASS_THRESHOLD,
    build_graph,
    get_provider_info,
)
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

st.set_page_config(page_title="Debate Coach Agent", page_icon="🎤", layout="centered")


# --------------------------------------------------------------------------- #
# Session helpers
# --------------------------------------------------------------------------- #
def init_session():
    st.session_state.setdefault("graph", None)
    st.session_state.setdefault("thread_id", None)
    st.session_state.setdefault("config", None)
    st.session_state.setdefault("started", False)
    st.session_state.setdefault("awaiting", False)   # waiting for user argument
    st.session_state.setdefault("finished", False)
    st.session_state.setdefault("transcript", [])    # list of (role, payload)
    st.session_state.setdefault("brief", None)


def reset_debate():
    for key in ("graph", "thread_id", "config", "started", "awaiting",
                "finished", "transcript", "brief"):
        st.session_state.pop(key, None)
    init_session()


def current_state():
    """Return the latest persisted graph state values for this thread."""
    return st.session_state.graph.get_state(st.session_state.config).values


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
def render_brief(state):
    pos = state.get("position", "?")
    with st.chat_message("assistant", avatar="🔎"):
        st.markdown(f"**Researcher** — I looked up current arguments on this topic.")
        st.info(f"You will defend the **'{pos.upper()}'** side. Make your opening argument below.")
        with st.expander("Research brief (both sides)", expanded=False):
            st.markdown("**Summary**")
            st.write(state.get("research", ""))
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Arguments FOR**")
                for a in state.get("arguments_for", []):
                    st.markdown(f"- {a}")
            with col2:
                st.markdown("**Arguments AGAINST**")
                for a in state.get("arguments_against", []):
                    st.markdown(f"- {a}")


def render_judge(round_entry):
    with st.chat_message("assistant", avatar="⚖️"):
        score = round_entry["score"]
        st.markdown(f"**Judge** — Round {round_entry['round']} score: **{score}/10**")
        c1, c2, c3 = st.columns(3)
        c1.metric("Logic", f"{round_entry['logic']}/10")
        c2.metric("Evidence", f"{round_entry['evidence']}/10")
        c3.metric("Clarity", f"{round_entry['clarity']}/10")
        st.write(round_entry["feedback"])
        if round_entry.get("strengths"):
            st.markdown("**Strengths:** " + "; ".join(round_entry["strengths"]))
        if round_entry.get("weaknesses"):
            st.markdown("**Weaknesses:** " + "; ".join(round_entry["weaknesses"]))


def render_challenger(challenger):
    with st.chat_message("assistant", avatar="🥊"):
        st.markdown("**Challenger** — Here is my counterargument:")
        st.warning(challenger["counterargument"])
        st.caption(f"💡 Rebuttal hint: {challenger['rebuttal_hint']}")


def render_coach(debrief, passed):
    with st.chat_message("assistant", avatar="🎓"):
        st.markdown("**Coach** — Final debrief")
        if passed:
            st.success(f"Verdict: {debrief['verdict']}")
        else:
            st.error(f"Verdict: {debrief['verdict']}")
        st.write(debrief["summary"])
        st.markdown("**Tips for next time:**")
        for tip in debrief.get("tips", []):
            st.markdown(f"- {tip}")


def render_user(text):
    with st.chat_message("user", avatar="🧑"):
        st.write(text)


def render_transcript():
    """Replay the whole conversation from the stored transcript."""
    for role, payload in st.session_state.transcript:
        if role == "brief":
            render_brief(payload)
        elif role == "user":
            render_user(payload)
        elif role == "judge":
            render_judge(payload)
        elif role == "challenger":
            render_challenger(payload)
        elif role == "coach":
            render_coach(payload["debrief"], payload["passed"])


# --------------------------------------------------------------------------- #
# Graph driving logic
# --------------------------------------------------------------------------- #
def start_debate(topic, position, threshold, max_rounds):
    st.session_state.graph = build_graph(MemorySaver())
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.config = {"configurable": {"thread_id": st.session_state.thread_id}}

    init_state = {
        "topic": topic,
        "position": position or None,   # None => researcher assigns a side
        "threshold": threshold,
        "max_rounds": max_rounds,
    }
    with st.spinner("Researching the topic and preparing your debate..."):
        st.session_state.graph.invoke(init_state, st.session_state.config)

    state = current_state()
    st.session_state.transcript.append(("brief", state))
    st.session_state.started = True
    st.session_state.awaiting = True
    st.session_state.finished = False


def submit_argument(text):
    """Resume the paused graph with the user's argument."""
    st.session_state.transcript.append(("user", text))

    with st.spinner("The judge is evaluating your argument..."):
        st.session_state.graph.invoke(
            Command(resume=text), st.session_state.config
        )

    state = current_state()

    # The judge always appends the just-scored round to history.
    last_round = state["history"][-1]
    st.session_state.transcript.append(("judge", last_round))

    if state.get("coach_debrief"):
        # Routed to the coach -> debate is over.
        st.session_state.transcript.append(
            ("coach", {"debrief": state["coach_debrief"], "passed": state.get("passed")})
        )
        st.session_state.awaiting = False
        st.session_state.finished = True
    else:
        # Routed to the challenger and looped back for a rebuttal.
        st.session_state.transcript.append(("challenger", state["challenger_response"]))
        st.session_state.awaiting = True


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
init_session()

st.title("🎤 Debate Coach Agent")
st.caption(
    "An iterative LangGraph agent: **research → argue → judge → challenge → "
    "retry → coach**. Defend your position until your argument is strong enough."
)

with st.sidebar:
    st.header("Setup")

    provider, api_ok, key_env = get_provider_info()
    if api_ok:
        st.success(f"LLM: {provider}  ✓  ({key_env} detected)")
    else:
        st.error(f"{key_env} missing. Add it to your .env (LLM_PROVIDER={provider}).")

    if os.getenv("TAVILY_API_KEY"):
        st.caption("Web search: Tavily")
    else:
        st.caption("Web search: DuckDuckGo (free fallback)")

    st.divider()

    topic = st.text_area(
        "Debate topic",
        value="AI will eliminate more jobs than it creates",
        height=80,
        disabled=st.session_state.started,
    )
    side = st.radio(
        "Your position",
        options=["Let the agent assign", "for", "against"],
        disabled=st.session_state.started,
    )
    threshold = st.slider(
        "Passing score", 5, 10, PASS_THRESHOLD, disabled=st.session_state.started
    )
    max_rounds = st.slider(
        "Max rounds", 1, 6, MAX_ROUNDS, disabled=st.session_state.started
    )

    if not st.session_state.started:
        if st.button("Start debate", type="primary", disabled=not api_ok):
            position = "" if side == "Let the agent assign" else side
            start_debate(topic.strip(), position, threshold, max_rounds)
            st.rerun()
    else:
        st.info(f"Thread ID: `{st.session_state.thread_id[:8]}…`")
        if st.button("New debate"):
            reset_debate()
            st.rerun()


if not st.session_state.started:
    st.info("Configure your debate in the sidebar and click **Start debate**.")
else:
    render_transcript()

    if st.session_state.finished:
        st.balloons() if current_state().get("passed") else None
        st.success("Debate complete. Start a new debate from the sidebar.")
    elif st.session_state.awaiting:
        prompt = st.chat_input("Type your argument / rebuttal here…")
        if prompt:
            submit_argument(prompt.strip())
            st.rerun()
