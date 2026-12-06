import sys
import json
from pathlib import Path
from typing import Optional, Literal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import mock_llm

from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from llm_client import call_llm


INPUT_FILE = ROOT / "data/processed/tickets.csv"
OUTPUT_FILE = ROOT / "outputs/ticket_extractions.jsonl"


class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal[
        "billing", "signal", "plan_change", "cancellation", "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


parser = PydanticOutputParser(pydantic_object=TicketRecord)


def llm_function(prompt_value):
    """Convert LangChain messages into the LLM client's message format."""
    role_mapping = {
        "system": "system",
        "human": "user",
        "ai": "assistant"
    }

    messages = [
        {
            "role": role_mapping[m.type],
            "content": m.content
        }
        for m in prompt_value.to_messages()
    ]

    return call_llm(
        messages=messages,
        temperature=0.0,
        max_tokens=300
    )


prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "TICKET EXTRACTOR\n"
        "Extract the subscriber information from the ticket.\n"
        "Follow the required JSON schema exactly.\n"
        "Do not add explanations.\n\n"
        "{format_instructions}"
    ),
    ("human", "{ticket}")
]).partial(
    format_instructions=parser.get_format_instructions()
)

# LangChain pipe chain.
chain = prompt | llm_function | StrOutputParser()


def extract_one(ticket_text):
    """Try once, then retry up to two times after validation failures."""
    prompt_value = prompt.format_prompt(ticket=ticket_text)

    base_messages = [
        {
            "role": "system" if m.type == "system" else "user",
            "content": m.content
        }
        for m in prompt_value.to_messages()
    ]

    last_error = None
    last_response = None

    for attempt in range(1, 4):
        if attempt == 1:
            response = chain.invoke({"ticket": ticket_text})
        else:
            retry_messages = base_messages + [
                {"role": "assistant", "content": last_response},
                {
                    "role": "user",
                    "content": "VALIDATION ERROR: " + last_error
                }
            ]

            response = call_llm(
                messages=retry_messages,
                temperature=0.0,
                max_tokens=300
            )

        last_response = str(response)

        try:
            record = parser.parse(last_response)
            return record, attempt

        except Exception as exc:
            last_error = str(exc)

    return None, 3


def main():
    if OUTPUT_FILE.exists():
        raise FileExistsError(
            f"{OUTPUT_FILE} already exists. Refusing to overwrite."
        )

    df = pd.read_csv(INPUT_FILE)

    print("Total tickets:", len(df))

    mock_llm.reset()

    results = []
    for index, row in df.iterrows():
        record, attempts = extract_one(str(row["text"]))

        if record is None:
            status = "manual_review"
            record_json = None
        elif attempts == 1:
            status = "success"
            record_json = record.model_dump_json()
        else:
            status = "success_after_retry"
            record_json = record.model_dump_json()

        results.append({
            "ticket_id": str(row["ticket_id"]),
            "status": status,
            "attempts": attempts,
            "record": record_json
        })

        if (index + 1) % 25 == 0:
            print(f"Processed {index + 1}/{len(df)} tickets")

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item) + "\n")

    result_df = pd.DataFrame(results)

    print("\nEXTRACTION SUMMARY")
    print("------------------------------")
    print(result_df["status"].value_counts().to_string())

    print("\nATTEMPT COUNTS")
    print(result_df["attempts"].value_counts().sort_index().to_string())

    print("\nTotal records:", len(results))
    print("Manual review:", (result_df["status"] == "manual_review").sum())
    print("Saved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
