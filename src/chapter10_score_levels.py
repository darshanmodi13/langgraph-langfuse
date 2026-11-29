from langchain_core.messages import HumanMessage, SystemMessage
from langfuse import Langfuse, get_client
from langfuse.langchain import CallbackHandler
from langgraph.graph import END, START, MessagesState, StateGraph

from common import llm

BILLING_WORDS = ["charge", "refund", "billing", "paid"]
BUG_WORDS = ["crash", "bug", "error", "fail"]
MAX_REPLY_CHARS = 400

langfuse = get_client()


# step1: state
class SupportState(MessagesState):
    category: str
    # Ids of the Langfuse observations (steps) for these nodes, so scores can point at one step
    classify_observation_id: str
    draft_observation_id: str


# step2: nodes
def classify(state: SupportState) -> dict:
    text = state.get("messages", [])[-1].content.lower()
    if any(word in text for word in BILLING_WORDS):
        category = "billing"
    elif any(word in text for word in BUG_WORDS):
        category = "bug"
    else:
        category = "general"
    return {
        "category": category,
        # Inside a node, the "current observation" is this node's step in the trace
        "classify_observation_id": langfuse.get_current_observation_id(),
    }


def draft_reply(state: SupportState) -> dict:
    system_prompt = SystemMessage(
        content=f"You are a helpful customer support assistant. Reply in 2-3 sentences to this {state.get('category')} issue."
    )
    response = llm.invoke([system_prompt] + state.get("messages", []))
    return {
        "messages": [response],
        "draft_observation_id": langfuse.get_current_observation_id(),
    }


# step3: graph
builder = StateGraph(SupportState)
builder.add_node("classify", classify)
builder.add_node("draft_reply", draft_reply)

builder.add_edge(START, "classify")
builder.add_edge("classify", "draft_reply")
builder.add_edge("draft_reply", END)

app = builder.compile()


# step4: find the "helpful" score config created in the UI (Settings → Scores)
def get_score_config_id(name: str) -> str:
    for config in langfuse.api.score_configs.get().data:
        if config.name == name:
            return config.id
    raise ValueError(f"Create a score config named '{name}' in Langfuse first")


# step5: run one ticket, then score one step at a time and the whole run
def handle_ticket(
    ticket_id: str, text: str, expected_category: str, helpful_config_id: str
) -> None:
    trace_id = Langfuse.create_trace_id(seed=ticket_id)
    result = app.invoke(
        {"messages": [HumanMessage(content=text)]},
        config={
            "callbacks": [CallbackHandler(trace_context={"trace_id": trace_id})],
            "metadata": {
                "langfuse_session_id": ticket_id,
                "langfuse_trace_name": "score-levels",
            },
        },
    )
    category = result.get("category")
    reply = result.get("messages", [])[-1].content
    is_correct = category == expected_category
    is_short = len(reply) <= MAX_REPLY_CHARS

    # Observation level: judges only the classify step
    langfuse.create_score(
        trace_id=trace_id,
        observation_id=result.get("classify_observation_id"),
        name="correct_category",
        value=1 if is_correct else 0,
        data_type="BOOLEAN",
        comment=f"expected '{expected_category}', got '{category}'",
    )
    # Observation level: judges only the draft_reply step
    langfuse.create_score(
        trace_id=trace_id,
        observation_id=result.get("draft_observation_id"),
        name="reply_length",
        value=len(reply),
        data_type="NUMERIC",
    )
    # Trace level, linked to the "helpful" config: judges the whole run.
    # A simple rule for now; chapter 12 replaces it with an LLM judge.
    langfuse.create_score(
        trace_id=trace_id,
        name="helpful",
        value=1 if is_correct and is_short else 0,
        data_type="BOOLEAN",
        config_id=helpful_config_id,
        comment=f"correct category: {is_correct}, under {MAX_REPLY_CHARS} chars: {is_short}",
    )

    print(f"\n===== {ticket_id} | customer: {text}")
    print(f"trace_id: {trace_id}")
    print(f"category: {category} (expected {expected_category}, correct: {is_correct})")
    print(f"reply ({len(reply)} chars): {reply}")


def main() -> None:
    # step6: graph visualization
    with open("graph.mmd", "w") as f:
        f.write(app.get_graph().draw_mermaid())

    helpful_config_id = get_score_config_id("helpful")

    # step7: tickets with the category we expect
    tickets = [
        ("ticket-1101", "I was charged twice on my invoice this month!", "billing"),
        ("ticket-1102", "The app crashes when I open settings.", "bug"),
        ("ticket-1103", "How do I change my profile picture?", "general"),
        # "fail" is a bug word, so the classifier gets this one wrong
        ("ticket-1104", "My card payment failed, please help.", "billing"),
    ]
    for ticket_id, text, expected_category in tickets:
        handle_ticket(ticket_id, text, expected_category, helpful_config_id)

    langfuse.flush()


if __name__ == "__main__":
    main()
