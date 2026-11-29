from dataclasses import dataclass

from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langfuse import Evaluation, get_client
from langfuse.api import NotFoundError
from langfuse.langchain import CallbackHandler
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime

from common import llm

PROMPT_NAME = "ticket-classifier"
DATASET_NAME = "support-tickets"
CATEGORIES = ["billing", "bug", "general"]

# 12 tickets with the right answer; "tricky" ones are easy to get wrong
TICKETS = [
    ("I was charged twice on my invoice this month!", "billing", "easy"),
    ("Please refund my last payment.", "billing", "easy"),
    ("My card payment failed, please help.", "billing", "tricky"),
    ("Can I switch from the monthly plan to the yearly plan?", "billing", "tricky"),
    ("The app crashes when I open settings.", "bug", "easy"),
    ("I get an error 500 when I upload a file.", "bug", "easy"),
    ("The export button does nothing when I click it.", "bug", "tricky"),
    ("The invoice PDF download link is broken.", "bug", "tricky"),
    ("How do I change my profile picture?", "general", "easy"),
    ("Is there a mobile app for Android?", "general", "easy"),
    ("How do I add a teammate to my workspace?", "general", "tricky"),
    ("The app is great, thanks for fixing the crash last week!", "general", "tricky"),
]

langfuse = get_client()


# step1: create the classifier prompt (v1 production, v2 staging), only the first time
def create_prompt_versions() -> None:
    try:
        langfuse.get_prompt(PROMPT_NAME)
        return  # already exists
    except NotFoundError:
        pass

    langfuse.create_prompt(
        name=PROMPT_NAME,
        prompt="Classify the support ticket as billing, bug or general. Answer with one word.",
        labels=["production"],
    )
    langfuse.create_prompt(
        name=PROMPT_NAME,
        prompt="Classify the support ticket. Answer with one word:\n"
        "- billing: charges, refunds, payments, plans and subscriptions\n"
        "- bug: something in the app is broken, crashes or does not work\n"
        "- general: how-to questions, feedback and everything else",
        labels=["staging"],
    )


# step2: create the dataset with its items, only the first time
def create_dataset() -> None:
    try:
        langfuse.get_dataset(DATASET_NAME)
        return  # already exists
    except NotFoundError:
        pass

    langfuse.create_dataset(
        name=DATASET_NAME, description="Support tickets with the expected category"
    )
    for text, category, difficulty in TICKETS:
        langfuse.create_dataset_item(
            dataset_name=DATASET_NAME,
            input={"ticket": text},
            expected_output={"category": category},
            metadata={"difficulty": difficulty},
        )


# step3: context (which prompt label this run uses)
@dataclass
class Context:
    prompt_label: str


# step4: state and nodes
class TicketState(MessagesState):
    category: str


def classify(state: TicketState, runtime: Runtime[Context]) -> dict:
    prompt = langfuse.get_prompt(PROMPT_NAME, label=runtime.context.prompt_label)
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
    answer = response.content.strip().lower().rstrip(".")
    # Anything outside the 3 categories counts as a wrong answer
    return {"category": answer if answer in CATEGORIES else f"invalid: {answer}"}


# step5: graph
builder = StateGraph(TicketState, context_schema=Context)
builder.add_node("classify", classify)
builder.add_edge(START, "classify")
builder.add_edge("classify", END)

app = builder.compile()


# step6: the task: what the experiment runs on every dataset item
def make_task(prompt_label: str):
    def task(*, item, **kwargs) -> str:
        result = app.invoke(
            {"messages": [HumanMessage(content=item.input["ticket"])]},
            # No trace_context here: the experiment already opened a trace for this item
            config={"callbacks": [CallbackHandler()]},
            context=Context(prompt_label=prompt_label),
        )
        return result.get("category")

    return task


# step7: evaluators: score each item, then the whole run
def correct_category(*, output, expected_output, **kwargs) -> Evaluation:
    expected = expected_output.get("category")
    return Evaluation(
        name="correct_category",
        value=1 if output == expected else 0,
        data_type="BOOLEAN",
        comment=f"expected '{expected}', got '{output}'",
    )


def accuracy(*, item_results, **kwargs) -> Evaluation:
    values = [
        evaluation.value
        for result in item_results
        for evaluation in result.evaluations
        if evaluation.name == "correct_category"
    ]
    return Evaluation(name="accuracy", value=sum(values) / len(values))


def main() -> None:
    # step8: graph visualization
    with open("graph.mmd", "w") as f:
        f.write(app.get_graph().draw_mermaid())

    create_prompt_versions()
    create_dataset()
    dataset = langfuse.get_dataset(DATASET_NAME)

    # step9: one experiment per prompt version, on the same 12 tickets
    for prompt_label in ["production", "staging"]:
        version = langfuse.get_prompt(PROMPT_NAME, label=prompt_label).version
        result = dataset.run_experiment(
            name=f"classifier prompt v{version}",
            description=f"prompt label: {prompt_label}",
            task=make_task(prompt_label),
            evaluators=[correct_category],
            run_evaluators=[accuracy],
            max_concurrency=1,  # one item at a time: a local model handles one request well
            metadata={"prompt_label": prompt_label},
        )
        print(result.format())

    langfuse.flush()


if __name__ == "__main__":
    main()
