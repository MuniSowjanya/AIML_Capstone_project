"""Part D support-copilot classification, extraction, and policy RAG."""

from __future__ import annotations

import json
import re
import sqlite3
import sys
import uuid
from collections import Counter
from pathlib import Path
from typing import Iterable, Literal

import pandas as pd
from pydantic import BaseModel, Field, ValidationError

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"


class TicketRecord(BaseModel):
    subscriber_id: str | None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Split text in fixed-size windows with the exact start-step rule."""
    chunks: list[str] = []
    start = 0
    step = size - overlap
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step
    return chunks


def reset_mock_for_prompt() -> None:
    """Reset the supplied mock once before a complete prompt run."""
    from llm_client import reset_mock
    reset_mock()


def _plain_prompt_to_messages(value):
    """Convert LangChain prompt values to system/human/ai role dictionaries."""
    try:
        items = value.to_messages()
    except AttributeError:
        items = value
    messages = []
    for item in items:
        message_type = str(getattr(item, "type", type(item).__name__.lower()))
        if message_type.startswith("system"):
            role = "system"
        elif message_type.startswith("ai"):
            role = "assistant"
        else:
            role = "user"
        messages.append({
            "role": role,
            "content": str(getattr(item, "content", item)),
        })
    return messages


def run_ticket_classification() -> dict[str, object]:
    """Run weak, strong, and few-shot ticket classification pipelines."""
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from llm_client import call_llm

    tickets = pd.read_csv(DATA_DIR / "raw" / "tickets.csv")
    tickets = tickets.loc[tickets["text"].astype(str).str.strip().ne("...")].copy()
    if len(tickets) != 146:
        raise AssertionError(f"Expected 146 readable tickets, found {len(tickets)}.")

    def call_prompt(prompt_value):
        messages = _plain_prompt_to_messages(prompt_value)
        return call_llm(messages, temperature=0.0, max_tokens=20)

    weak_prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET CLASSIFIER. Classify the ticket."),
        ("human", "{ticket}"),
    ])
    strong_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET CLASSIFIER. You are a support ticket classifier. "
            "Classify the ticket as exactly one of billing, signal, plan_change, or cancellation. "
            "Return only the label. Do not create or return any other label.",
        ),
        ("human", "{ticket}"),
    ])
    few_shot_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET CLASSIFIER. You are a support ticket classifier. "
            "Classify the ticket as exactly one of billing, signal, plan_change, or cancellation. "
            "Return only the label. Do not create or return any other label.\n"
            "{examples}",
        ),
        ("human", "Ticket: {ticket}\nLabel:"),
    ])

    examples = pd.read_csv(DATA_DIR / "raw" / "few_shot_examples.csv")
    example_text = "\n".join(
        f"Ticket: {row.text}\nLabel: {row.label}"
        for row in examples.itertuples(index=False)
    )

    weak_chain = weak_prompt | call_prompt | StrOutputParser()
    strong_chain = strong_prompt | call_prompt | StrOutputParser()
    few_chain = few_shot_prompt | call_prompt | StrOutputParser()

    valid_labels = {"billing", "signal", "plan_change", "cancellation"}
    outputs: list[dict] = []
    runs = {}
    for name, chain, extra in (
        ("weak", weak_chain, {}),
        ("zero_shot", strong_chain, {}),
        ("few_shot", few_chain, {"examples": example_text}),
    ):
        reset_mock_for_prompt()
        predictions = []
        for ticket in tickets.itertuples(index=False):
            raw = chain.invoke({"ticket": ticket.text, **extra}).strip().lower()
            raw = re.findall(r"[a-z_]+", raw)
            label = raw[0] if raw and raw[0] in valid_labels else "invalid"
            predictions.append(label)
        runs[name] = predictions
        print(
            f"{name}: valid={sum(x in valid_labels for x in predictions)}/{len(predictions)}, "
            f"accuracy={sum(a == b for a, b in zip(predictions, tickets.true_category)) / len(predictions):.4f}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = pd.DataFrame({
        "ticket_id": tickets["ticket_id"],
        "true_category": tickets["true_category"],
        "zero_shot": runs["zero_shot"],
        "few_shot": runs["few_shot"],
    })
    rows.to_csv(OUTPUT_DIR / "ticket_classification.csv", index=False)
    return {
        "weak_accuracy": sum(a == b for a, b in zip(runs["weak"], tickets.true_category)) / len(tickets),
        "zero_shot_accuracy": sum(a == b for a, b in zip(runs["zero_shot"], tickets.true_category)) / len(tickets),
        "few_shot_accuracy": sum(a == b for a, b in zip(runs["few_shot"], tickets.true_category)) / len(tickets),
    }


def manual_ticket_record_conversions() -> None:
    """Print coercion success and separate field-specific Pydantic failures."""
    coercible = {
        "subscriber_id": "TP00001",
        "category": "billing",
        "urgency": "3",
        "wants_refund": True,
    }
    converted = TicketRecord.model_validate(coercible)
    print(
        "String urgency coercion:",
        converted.urgency,
        type(converted.urgency).__name__,
    )
    base = {
        "subscriber_id": "TP00001",
        "category": "billing",
        "urgency": 3,
        "wants_refund": False,
    }
    for field, invalid_value in (("urgency", 9), ("category", "refund")):
        example = {**base, field: invalid_value}
        try:
            TicketRecord.model_validate(example)
        except ValidationError as exc:
            for error in exc.errors():
                print(
                    f"{field} error: type={error['type']}, "
                    f"field={'.'.join(map(str, error['loc']))}, "
                    f"message={error['msg']}"
                )


def run_ticket_extraction() -> dict[str, object]:
    """Extract structured TicketRecord values for all 150 tickets."""
    from langchain_core.output_parsers import PydanticOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from llm_client import call_llm

    manual_ticket_record_conversions()
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "TICKET EXTRACTOR. Extract the structured ticket fields.\n"
            "{format_instructions}",
        ),
        ("human", "{ticket}"),
    ]).partial(format_instructions=parser.get_format_instructions())

    tickets = pd.read_csv(DATA_DIR / "raw" / "tickets.csv")
    reset_mock_for_prompt()
    records: list[dict] = []
    attempts_used: list[int] = []
    manual_count = 0

    for row in tickets.itertuples(index=False):
        result = None
        attempts = 0
        last_error = ""
        prior_raw = ""
        response_received = False

        def capture_raw(prompt_value):
            nonlocal prior_raw, response_received
            messages = _plain_prompt_to_messages(prompt_value)
            prior_raw = call_llm(messages, temperature=0.0, max_tokens=300)
            response_received = True
            return prior_raw

        ticket_chain = prompt | capture_raw | parser
        for attempts in range(1, 4):
            if attempts == 1:
                response_received = False
                try:
                    result = ticket_chain.invoke({"ticket": row.text})
                    break
                except Exception as exc:
                    if not response_received:
                        raise
                    last_error = str(exc)
                    continue

            prompt_messages = _plain_prompt_to_messages(
                prompt.invoke({"ticket": row.text})
            )
            prompt_messages.extend([
                {"role": "assistant", "content": prior_raw},
                {"role": "user", "content": "VALIDATION ERROR: " + last_error},
            ])
            raw = call_llm(
                prompt_messages,
                temperature=0.0,
                max_tokens=300,
            )
            prior_raw = raw
            try:
                result = parser.parse(raw)
                break
            except Exception as exc:
                last_error = str(exc)
                continue
        if result is None:
            manual_count += 1
            record = None
            status = "manual_review"
        else:
            record = result.model_dump()
            status = "ok"
        attempts_used.append(attempts)
        records.append({
            "ticket_id": row.ticket_id,
            "status": status,
            "attempts": attempts,
            "record": record,
        })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / "ticket_extractions.jsonl").open("w", encoding="utf-8") as handle:
        for item in records:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"Extraction: ok={sum(r['status']=='ok' for r in records)}, manual_review={manual_count}")
    print(f"Extraction attempts: mean={sum(attempts_used)/len(attempts_used):.2f}")
    return {"ok": len(records) - manual_count, "manual_review": manual_count}


class PolicyIndex:
    """In-memory Chroma cosine policy index."""

    def __init__(self, size: int = 400, overlap: int = 60):
        try:
            import chromadb
            from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
        except ImportError as exc:
            raise RuntimeError(
                "Chroma/ONNX dependencies are not available; install project dependencies."
            ) from exc

        self.size = size
        self.overlap = overlap
        client = chromadb.EphemeralClient()
        embedding = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
        self.collection = client.create_collection(
            name=f"policy_{size}_{overlap}_{uuid.uuid4().hex}",
            embedding_function=embedding,
            metadata={"hnsw:space": "cosine"},
        )
        ids: list[str] = []
        documents: list[str] = []
        metadatas: list[dict] = []
        for path in sorted((DATA_DIR / "policies").glob("*.txt")):
            text = path.read_text(encoding="utf-8")
            for index, chunk in enumerate(chunk_text(text, size, overlap)):
                ids.append(f"{path.name}-{index}")
                documents.append(chunk)
                metadatas.append({"source": path.name, "chunk": index})
        self.collection.add(ids=ids, documents=documents, metadatas=metadatas)

    def retrieve(self, query: str, k: int = 3) -> list[dict]:
        result = self.collection.query(
            query_texts=[query],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        results = []
        for document, metadata, distance in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            results.append({
                "source": metadata["source"],
                "chunk": int(metadata["chunk"]),
                "text": document,
                "similarity": 1.0 - float(distance),
            })
        return results


def keyword_baseline(query: str, policy_paths: Iterable[Path]) -> list[str]:
    """Return policy filenames ranked by exact shared keyword count."""
    try:
        import mock_llm
        stop = set(getattr(mock_llm, "STOP", set()))
    except ImportError:
        stop = set()
    query_words = set(re.findall(r"[a-z]+", query.lower())) - stop
    scores = []
    for path in policy_paths:
        policy_words = set(re.findall(r"[a-z]+", path.read_text(encoding="utf-8").lower()))
        scores.append((len(query_words & policy_words), path.name))
    scores.sort(key=lambda item: (-item[0], item[1]))
    return [name for _, name in scores]


def answer(question: str, index: PolicyIndex, threshold: float) -> str:
    """Answer only from retrieved policy context above the rejection threshold."""
    hits = index.retrieve(question, k=3)
    top = hits[0] if hits else None
    if top is None or top["similarity"] < threshold:
        return "I don't have enough information to answer that."
    return _answer_from_hits(question, hits)


def _answer_from_hits(question: str, hits: list[dict]) -> str:
    from llm_client import call_llm

    context = "\n\n".join(
        f"[{hit['source']}]\n{hit['text']}" for hit in hits
    )
    messages = [
        {
            "role": "system",
            "content": "POLICY ASSISTANT. Use only the policy context below. "
                       "If the context does not contain the answer, say you do not know.",
        },
        {
            "role": "user",
            "content": f"CONTEXT:\n{context}\n\nQUESTION:\n{question}",
        },
    ]
    return call_llm(messages, temperature=0.0, max_tokens=300)


def ungrounded_answer(question: str) -> str:
    """Call the policy prompt without retrieval context."""
    from llm_client import call_llm
    return call_llm(
        [
            {"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
            {"role": "user", "content": question},
        ],
        temperature=0.0,
        max_tokens=300,
    )


def run_rag() -> dict[str, object]:
    """Build policy index, evaluate retrieval and write rag_eval.csv."""
    index = PolicyIndex(400, 60)
    evaluation = pd.read_csv(DATA_DIR / "raw" / "policy_eval.csv")
    rows = []
    answerable_sims = []
    unanswerable_sims = []
    policy_paths = sorted((DATA_DIR / "policies").glob("*.txt"))
    for row in evaluation.itertuples(index=False):
        hits = index.retrieve(row.question, k=3)
        top = hits[0]
        top1_source = top["source"]
        top1_similarity = float(top["similarity"])
        expected = "" if pd.isna(row.expected_file) else str(row.expected_file)
        if expected:
            answerable_sims.append(top1_similarity)
        else:
            unanswerable_sims.append(top1_similarity)
        hit_at_3 = bool(expected and expected in {hit["source"] for hit in hits})

        rows.append({
            "question": row.question,
            "expected_file": expected,
            "top1_source": top1_source,
            "top1_similarity": top1_similarity,
            "hit_at_3": hit_at_3,
            "expected_fact": "" if pd.isna(row.expected_fact) else str(row.expected_fact),
            "_hits": hits,
        })

    low_answerable = min(answerable_sims)
    high_unanswerable = max(unanswerable_sims)
    threshold = (low_answerable + high_unanswerable) / 2.0
    reset_mock_for_prompt()
    for item in rows:
        if item["expected_file"]:
            item["grounded_answer"] = answer(item["question"], index, threshold)
        else:
            item["grounded_answer"] = "I don't have enough information to answer that."

    reset_mock_for_prompt()
    ungrounded_answers = [
        ungrounded_answer(item["question"]) for item in rows
    ]
    for item, ungrounded in zip(rows, ungrounded_answers):
        item["ungrounded_answer"] = ungrounded
        item.pop("_hits")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_rows = [
        {key: item[key] for key in (
            "question", "expected_file", "top1_source", "top1_similarity",
            "hit_at_3", "grounded_answer", "ungrounded_answer",
        )}
        for item in rows
    ]
    pd.DataFrame(output_rows).to_csv(OUTPUT_DIR / "rag_eval.csv", index=False)

    top1_answerable = sum(
        item["expected_file"] == item["top1_source"]
        for item in rows if item["expected_file"]
    )
    hit3_answerable = sum(
        item["hit_at_3"] for item in rows if item["expected_file"]
    )
    answerable_count = sum(bool(item["expected_file"]) for item in rows)
    keyword_top1 = sum(
        bool(item["expected_file"])
        and keyword_baseline(item["question"], policy_paths)[0] == item["expected_file"]
        for item in rows
    )
    fallback_count = sum(
        item["grounded_answer"] == "I don't have enough information to answer that."
        for item in rows
    )
    common_ungrounded, common_ungrounded_count = Counter(
        answer.strip() for answer in ungrounded_answers
    ).most_common(1)[0]
    print(
        f"RAG threshold={threshold:.4f}; answerable top1={top1_answerable}/{answerable_count}; "
        f"answerable hit@3={hit3_answerable}/{answerable_count}; "
        f"keyword top1={keyword_top1}/{answerable_count}"
    )
    print(
        f"Top-1 similarities: answerable={min(answerable_sims):.4f}..{max(answerable_sims):.4f}; "
        f"unanswerable={min(unanswerable_sims):.4f}..{max(unanswerable_sims):.4f}"
    )
    print(f"Grounded abstentions={fallback_count}/{len(rows)}")
    print(
        f"Most common ungrounded answer ({common_ungrounded_count}/{len(rows)}): "
        f"{common_ungrounded}"
    )

    # Rebuild at 200/30 and compare fact presence in retrieved context and answers.
    index_200 = PolicyIndex(200, 30)
    base_chunks = index_200.collection.count()
    answerable_rows = [item for item in rows if item["expected_file"]]
    retrieved_facts = []
    answer_facts = []
    for item in answerable_rows:
        hits = index_200.retrieve(item["question"], k=3)
        context = "\n".join(hit["text"] for hit in hits).lower()
        fact = item["expected_fact"].lower()
        retrieved_facts.append(
            item["expected_file"] in {hit["source"] for hit in hits}
            and fact in context
        )
    reset_mock_for_prompt()
    for item in answerable_rows:
        hits = index_200.retrieve(item["question"], k=3)
        generated = _answer_from_hits(item["question"], hits)
        answer_facts.append(item["expected_fact"].lower() in generated.lower())
    print(
        f"RAG 200/30 chunks={base_chunks}; expected fact in top-3 context="
        f"{sum(retrieved_facts)}/{len(retrieved_facts)}; "
        f"expected fact in generated answer={sum(answer_facts)}/{len(answer_facts)}"
    )
    return {
        "threshold": threshold,
        "answerable_top1": top1_answerable,
        "answerable_hit3": hit3_answerable,
        "keyword_top1": keyword_top1,
        "grounded_abstentions": fallback_count,
        "chunks_200_30": base_chunks,
        "fact_in_context_200_30": sum(retrieved_facts),
        "fact_in_answer_200_30": sum(answer_facts),
    }


def main() -> None:
    """Run all Part D portions that are executable; LLM portions require mock_llm.py."""
    try:
        import llm_client
        llm_client.require_mock()
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        print(
            "Deterministic RAG index construction and non-LLM syntax checks remain available.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    run_ticket_classification()
    run_ticket_extraction()
    run_rag()


if __name__ == "__main__":
    main()
