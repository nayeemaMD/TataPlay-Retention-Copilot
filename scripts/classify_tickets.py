import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import mock_llm

from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from llm_client import call_llm

INPUT_FILE = Path("data/processed/tickets.csv")
EXAMPLES_FILE = Path("data/raw/few_shot_examples.csv")
OUTPUT_FILE = Path("outputs/ticket_classification.csv")

VALID_LABELS = {"billing", "signal", "plan_change", "cancellation"}

def llm_function(prompt_value):
    """Convert LangChain messages and call the reliable LLM client."""
    messages = []

    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    for message in prompt_value.to_messages():
        messages.append({
            "role": role_mapping[message.type],
            "content": message.content
        })

    return call_llm(
        messages=messages,
        temperature=0.0,
        max_tokens=50
    )

def build_chain(system_prompt):
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}")
    ])

    return prompt | llm_function | StrOutputParser()

def run_experiment(name, chain, tickets):
    print(f"\nRunning {name}...")

    mock_llm.reset()
    predictions = []

    for ticket in tickets:
        prediction = chain.invoke({"ticket": ticket})
        predictions.append(str(prediction).strip())

    valid_count = sum(p in VALID_LABELS for p in predictions)

    print(f"Valid predictions: {valid_count}/{len(tickets)}")

    return predictions

def main():
    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"{OUTPUT_FILE} already exists. Refusing to overwrite it."
        )

    tickets_df = pd.read_csv(INPUT_FILE)
    examples_df = pd.read_csv(EXAMPLES_FILE)

    # Exclude unreadable tickets while preserving original file order.
    readable = tickets_df[
        tickets_df["text"].astype(str).str.strip().ne("...")
    ].copy()

    ticket_texts = readable["text"].astype(str).tolist()
    true_labels = readable["true_category"].astype(str).tolist()

    print("Readable tickets:", len(readable))
    print("Few-shot examples:", len(examples_df))

    # 1. Weak prompt
    weak_system = (
        "TICKET CLASSIFIER. Classify the ticket."
    )

    # 2. Strong zero-shot prompt
    zero_system = """
TICKET CLASSIFIER.

You are a customer-support ticket classification system.
Classify the given ticket into exactly one of these four categories:
billing, signal, plan_change, cancellation.

Return only the label.
Do not explain your answer.
Do not create any additional labels.
Use only the four labels listed above.
""".strip()

    # 3. Few-shot prompt using all 13 supplied examples
    example_lines = []

    for _, row in examples_df.iterrows():
        example_lines.append(
            f"Ticket: {row['text']}\nLabel: {row['label']}"
        )

    few_system = zero_system + "\n\nExamples:\n\n" + "\n\n".join(example_lines)

    weak_chain = build_chain(weak_system)
    zero_chain = build_chain(zero_system)
    few_chain = build_chain(few_system)

    weak_predictions = run_experiment(
        "Weak prompt", weak_chain, ticket_texts
    )

    zero_predictions = run_experiment(
        "Zero-shot prompt", zero_chain, ticket_texts
    )

    few_predictions = run_experiment(
        "Few-shot prompt", few_chain, ticket_texts
    )

    # Report accuracy and valid-label counts.
    print("\nCLASSIFICATION COMPARISON")
    print("-" * 65)

    for name, predictions in [
        ("Weak", weak_predictions),
        ("Zero-shot", zero_predictions),
        ("Few-shot", few_predictions)
    ]:
        valid_count = sum(p in VALID_LABELS for p in predictions)
        correct_count = sum(
            p == actual
            for p, actual in zip(predictions, true_labels)
        )

        accuracy = correct_count / len(true_labels)

        print(
            f"{name:12} | Valid: {valid_count:3}/{len(tickets_df[tickets_df['text'].astype(str).str.strip().ne('...')]):3}"
            f" | Correct: {correct_count:3}"
            f" | Accuracy: {accuracy:.2%}"
        )

    # Show few-shot errors for analysis.
    print("\nFEW-SHOT MISCLASSIFICATIONS")
    errors = []

    for ticket_id, text, actual, predicted in zip(
        readable["ticket_id"],
        ticket_texts,
        true_labels,
        few_predictions
    ):
        if predicted != actual:
            errors.append({
                "ticket_id": ticket_id,
                "text": text,
                "true_category": actual,
                "few_shot": predicted
            })

    for error in errors:
        print("\n", error)

    # Save the requested comparison file.
    results = pd.DataFrame({
        "ticket_id": readable["ticket_id"].values,
        "true_category": true_labels,
        "zero_shot": zero_predictions,
        "few_shot": few_predictions
    })

    results.to_csv(OUTPUT_FILE, index=False)

    print("\nSaved:", OUTPUT_FILE)
    print("Output shape:", results.shape)

if __name__ == "__main__":
    main()
