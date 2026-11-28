from dataclasses import dataclass

from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langfuse import get_client
from langfuse.api import NotFoundError
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime

from common import llm

PROMPT_NAME = "support-chat"
COMPANY = "CloudDesk"

langfuse = get_client()


# step1: create two prompt versions in Langfuse, only the first time (later, edit them in the UI)
def create_prompt_versions() -> None:
    try:
        langfuse.get_prompt(PROMPT_NAME, type="chat")
        return  # already exists
    except NotFoundError:
        pass

    # v1: what customers get today
    langfuse.create_prompt(
        name=PROMPT_NAME,
        type="chat",
        prompt=[
            {
                "role": "system",
                "content": "You are a support agent for {{company}}. Answer in 2-3 sentences.",
            },
            # A slot for the whole conversation, filled by the code on every call
            {"type": "placeholder", "name": "history"},
        ],
        labels=["production"],
    )
    # v2: a change we want to try before customers see it
    langfuse.create_prompt(
        name=PROMPT_NAME,
        type="chat",
        prompt=[
            {
                "role": "system",
                "content": "You are a support agent for {{company}}. Greet the customer by name, "
                "answer in 2-3 sentences and end with one clear next step.",
            },
            {"type": "placeholder", "name": "history"},
        ],
        labels=["staging"],
    )


# step2: context (which prompt label this run uses; passed with every invoke)
@dataclass
class Context:
    prompt_label: str


# step3: nodes
def call_support_agent(state: MessagesState, runtime: Runtime[Context]) -> dict:
    print("messages", state.get("messages", []))
    # Fetched by label (cached for 60s): moving a label in the UI changes the version, no code change
    prompt = langfuse.get_prompt(
        PROMPT_NAME, type="chat", label=runtime.context.prompt_label
    )
    template = ChatPromptTemplate(
        prompt.get_langchain_prompt(),
        # Links the generation to this prompt version in Langfuse
        metadata={"langfuse_prompt": prompt},
    )
    chain = template | llm
    response = chain.invoke({"company": COMPANY, "history": state.get("messages", [])})
    return {"messages": [response]}


# step4: graph
builder = StateGraph(MessagesState, context_schema=Context)
builder.add_node("call_support_agent", call_support_agent)
builder.add_edge(START, "call_support_agent")
builder.add_edge("call_support_agent", END)

app = builder.compile(checkpointer=InMemorySaver())


def chat(thread_id: str, prompt_label: str, text: str) -> str:
    config = {
        "configurable": {"thread_id": thread_id},
        "callbacks": [CallbackHandler()],
        "metadata": {
            "langfuse_session_id": thread_id,
            "langfuse_tags": [prompt_label],
            "langfuse_trace_name": "prompt-versions",
        },
    }
    result = app.invoke(
        {"messages": [HumanMessage(content=text)]},
        config=config,
        context=Context(prompt_label=prompt_label),
    )
    return result.get("messages", [])[-1].content


def main() -> None:
    # step5: graph visualization
    with open("graph.mmd", "w") as f:
        f.write(app.get_graph().draw_mermaid())

    create_prompt_versions()

    # step6: the same 2-turn conversation with each prompt version
    for prompt_label in ["production", "staging"]:
        version = langfuse.get_prompt(
            PROMPT_NAME, type="chat", label=prompt_label
        ).version
        thread_id = f"chapter9-{prompt_label}"
        print(f"\n===== label: {prompt_label} (version {version}) =====")
        for text in [
            "Hi, I am Alex. I was charged twice this month.",
            "What is my name, and what should I do now?",
        ]:
            print(f"user: {text}")
            print(f"bot : {chat(thread_id, prompt_label, text)}\n")

    langfuse.flush()


if __name__ == "__main__":
    main()
