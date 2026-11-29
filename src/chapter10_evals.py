from langchain_core.messages import HumanMessage, SystemMessage
from langfuse import Langfuse, get_client
from langfuse.langchain import CallbackHandler
from langgraph.graph import END, START, MessagesState, StateGraph

from common import llm

BILLING_WORDS = ["charge", "refund", "billing", "paid"]
BUG_WORDS = ["crash", "bug", "error", "fail"]

langfuse = get_client()


# step1: state
class SupportState(MessagesState):
    category: str


# step2: nodes
def classify(state: SupportState) -> dict:
    text = state.get("messages", [])[-1].content.lower()
    if any(word in text for word in BILLING_WORDS):
        return {"category": "billing"}
    if any(word in text for word in BUG_WORDS):
        return {"category": "bug"}
    return {"category": "general"}


def draft_reply(state: SupportState) -> dict:
    system_prompt = SystemMessage(
        content=f"You are a helpful customer support assistant. Reply in 2-3 sentences to this {state.get('category')} issue."
    )
    response = llm.invoke([system_prompt] + state.get("messages", []))
    return {"messages": [response]}


# step3: graph
builder = StateGraph(SupportState)
builder.add_node("classify", classify)
builder.add_node("draft_reply", draft_reply)

builder.add_edge(START, "classify")
builder.add_edge("classify", "draft_reply")
builder.add_edge("draft_reply", END)

app = builder.compile()


# step4: run one ticket, then attach scores to its trace
def handle_ticket(ticket_id: str, text: str, expected_category: str) -> None:
    # We choose the trace id before the run, so we already know where to attach scores
    trace_id = Langfuse.create_trace_id(seed=ticket_id)
    result = app.invoke(
        {"messages": [HumanMessage(content=text)]},
        config={
            "callbacks": [CallbackHandler(trace_context={"trace_id": trace_id})],
            "metadata": {
                "langfuse_session_id": ticket_id,
                "langfuse_trace_name": "scored-ticket",
            },
        },
    )
    category = result.get("category")
    reply = result.get("messages", [])[-1].content

    # BOOLEAN: was our keyword classifier right?
    is_correct = category == expected_category
    langfuse.create_score(
        trace_id=trace_id,
        name="correct_category",
        value=1 if is_correct else 0,
        data_type="BOOLEAN",
        comment=f"expected '{expected_category}', got '{category}'",
    )
    # NUMERIC: how long was the reply?
    langfuse.create_score(
        trace_id=trace_id,
        name="reply_length",
        value=len(reply),
        data_type="NUMERIC",
        comment="characters in the reply",
    )
    # CATEGORICAL: which category was used (a label to filter and group by)
    langfuse.create_score(
        trace_id=trace_id,
        name="detected_category",
        value=category,
        data_type="CATEGORICAL",
    )

    print(f"\n===== {ticket_id} | customer: {text}")
    print(f"category: {category} (expected {expected_category}, correct: {is_correct})")
    print(f"reply ({len(reply)} chars): {reply}")


def main() -> None:
    # step5: graph visualization
    with open("graph.mmd", "w") as f:
        f.write(app.get_graph().draw_mermaid())

    # step6: tickets with the category we expect
    tickets = [
        ("ticket-1001", "I was charged twice on my invoice this month!", "billing"),
        ("ticket-1002", "The app crashes when I open settings.", "bug"),
        ("ticket-1003", "How do I change my profile picture?", "general"),
        # "fail" is a bug word, so the classifier gets this one wrong: correct_category = 0
        ("ticket-1004", "My card payment failed, please help.", "billing"),
    ]
    for ticket_id, text, expected_category in tickets:
        handle_ticket(ticket_id, text, expected_category)

    langfuse.flush()


if __name__ == "__main__":
    main()
