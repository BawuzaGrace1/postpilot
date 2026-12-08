r"""LangGraph agent with guard -> agent <-> tools loop and a human-in-the-loop review node.

START -> guard --blocked--> END
            \--ok--> agent --tool calls--> tools -> agent
                       |--propose_post--> review (interrupt) -> agent
                       |--no tool calls--> END
"""
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, trim_messages
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from src.config import MAX_HISTORY_MESSAGES
from src.tools import propose_post


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    blocked: bool


def text_of(msg) -> str:
    """Message content may be a string or a list of blocks (Anthropic)."""
    c = msg.content
    if isinstance(c, str):
        return c
    return "".join(b.get("text", "") for b in c if isinstance(b, dict))


def last_human_text(messages) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return text_of(m)
    return ""


def build_graph(llm, tools, system_prompt: str, guard, drafts, user: str, checkpointer=None):
    llm_t = llm.bind_tools(list(tools) + [propose_post])
    tool_node = ToolNode(tools, handle_tool_errors=True)

    def guard_node(state: AgentState):
        result = guard.check(last_human_text(state["messages"]))
        if result.allowed:
            return {"blocked": False}
        return {"blocked": True,
                "messages": [AIMessage(content=f"🚫 I can't help with that. {result.reason}")]}

    def agent_node(state: AgentState):
        history = trim_messages(state["messages"], max_tokens=MAX_HISTORY_MESSAGES,
                                token_counter=len, strategy="last", start_on="human")
        return {"messages": [llm_t.invoke([SystemMessage(content=system_prompt)] + history)]}

    def review_node(state: AgentState):
        last = state["messages"][-1]
        out = []
        for call in last.tool_calls:
            if call["name"] != "propose_post":
                out.append(ToolMessage(content="Skipped. Call this tool again on its own.",
                                       tool_call_id=call["id"]))
                continue
            args = call["args"]
            # Execution pauses here until the UI resumes with the user's decision.
            decision = interrupt({"platform": args.get("platform", ""),
                                  "content": args.get("content", "")})
            action = decision.get("action")
            if action == "approve":
                final = decision.get("content") or args.get("content", "")
                draft_id = drafts.save(user, args.get("platform", ""), final)
                msg = f"APPROVED by the user and saved as draft {draft_id}. Final text: {final}"
            elif action == "revise":
                msg = (f"User requested changes: {decision.get('feedback', '')}. "
                       "Revise and call propose_post again.")
            else:
                msg = "User REJECTED this draft. Ask what they would prefer instead."
            out.append(ToolMessage(content=msg, tool_call_id=call["id"]))
        return {"messages": out}

    def route_guard(state: AgentState):
        return "end" if state["blocked"] else "agent"

    def route_agent(state: AgentState):
        calls = getattr(state["messages"][-1], "tool_calls", None) or []
        if not calls:
            return "end"
        return "review" if any(c["name"] == "propose_post" for c in calls) else "tools"

    g = StateGraph(AgentState)
    g.add_node("guard", guard_node)
    g.add_node("agent", agent_node)
    g.add_node("tools", tool_node)
    g.add_node("review", review_node)
    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", route_guard, {"end": END, "agent": "agent"})
    g.add_conditional_edges("agent", route_agent, {"end": END, "tools": "tools", "review": "review"})
    g.add_edge("tools", "agent")
    g.add_edge("review", "agent")
    return g.compile(checkpointer=checkpointer)


def pending_review(snapshot) -> dict | None:
    for task in snapshot.tasks:
        for intr in task.interrupts:
            return intr.value
    return None


def run_graph(graph, payload, thread_id: str):
    """Run (or resume) the graph. Returns (new_messages, pending_review_payload_or_None)."""
    config = {"configurable": {"thread_id": thread_id}}
    snap = graph.get_state(config)
    before = len(snap.values.get("messages", [])) if snap.values else 0
    graph.invoke(payload, config)
    snap = graph.get_state(config)
    return snap.values["messages"][before:], pending_review(snap)
