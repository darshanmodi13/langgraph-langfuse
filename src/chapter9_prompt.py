from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langfuse import get_client
from langfuse.langchain import CallbackHandler
from langgraph.graph import END, START, MessagesState, StateGraph

from common import llm

PROMPT_NAME = "support-agent"  # created and edited in the Langfuse UI (Prompts)

langfuse = get_client()


# step1: nodes
def call_support_agent(state: MessagesState) -> dict:
    # Fetched on every call (cached by the SDK for 60s), so a new version needs no code change
    prompt = langfuse.get_prompt(PROMPT_NAME, label="latest")

    template = ChatPromptTemplate(
        [
            ("system", prompt.get_langchain_prompt()),
            MessagesPlaceholder("messages"),
        ],
        # Links the generation to this prompt version in Langfuse
        metadata={"langfuse_prompt": prompt},
    )
    chain = template | llm
    response = chain.invoke({"messages": state.get("messages", [])})
    return {"messages": [response]}


# step2: graph
builder = StateGraph(MessagesState)
builder.add_node("call_support_agent", call_support_agent)
builder.add_edge(START, "call_support_agent")
builder.add_edge("call_support_agent", END)

app = builder.compile()


def main() -> None:
    # step3: graph visualization
    with open("graph.mmd", "w") as f:
        f.write(app.get_graph().draw_mermaid())

    # step4: run
    query = "How do I update my billing email address on the account settings page?"
    print(f"\nuser: {query}")
    result = app.invoke(
        {"messages": [HumanMessage(content=query)]},
        config={
            "callbacks": [CallbackHandler()],
            "metadata": {
                "langfuse_session_id": "chapter-9",
                "langfuse_trace_name": "prompt",
            },
        },
    )
    print(f"bot : {result.get('messages', [])[-1].content}")

    langfuse.flush()


if __name__ == "__main__":
    main()
