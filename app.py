from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import streamlit as st
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer


APP_DIR = Path(__file__).resolve().parent

COURSE_TO_SLUG = {
    "Python Programming": "python_programming",
    "Computational Data Science": "computational_data_science",
    "Database Systems": "database_systems",
}

DEFAULT_EMBEDDING_MODEL = (
    "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
)
GENERATION_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

TOP_K = 3
CANDIDATE_K = 30
MIN_SCORE = 0.30
MIN_CHUNK_WORDS = 25

NO_ANSWER_MESSAGE = (
    "I could not find this information in the selected course materials."
)


@dataclass
class ArtifactBundle:
    chunks: list[dict[str, Any]]
    indexes: dict[str, faiss.Index]
    maps: dict[str, list[int]]
    config: dict[str, Any]


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(
            f"Required file is missing: {path.name}\n"
            "Place app.py beside all extracted FAISS and JSON artifact files."
        )


@st.cache_resource(show_spinner="Loading saved RAG indexes...")
def load_artifacts() -> ArtifactBundle:
    chunks_path = APP_DIR / "course_chunks.json"
    config_path = APP_DIR / "rag_config.json"

    require_file(chunks_path)
    require_file(config_path)

    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))

    indexes: dict[str, faiss.Index] = {}
    maps: dict[str, list[int]] = {}

    for course_name, slug in COURSE_TO_SLUG.items():
        index_path = APP_DIR / f"{slug}.faiss"
        map_path = APP_DIR / f"{slug}_map.json"

        require_file(index_path)
        require_file(map_path)

        indexes[course_name] = faiss.read_index(str(index_path))
        maps[course_name] = json.loads(
            map_path.read_text(encoding="utf-8")
        )

    return ArtifactBundle(
        chunks=chunks,
        indexes=indexes,
        maps=maps,
        config=config,
    )


@st.cache_resource(show_spinner="Loading the embedding model...")
def load_embedding_model(model_name: str) -> SentenceTransformer:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return SentenceTransformer(model_name, device=device)


@st.cache_resource(show_spinner="Loading Qwen2.5-1.5B-Instruct...")
def load_generation_model():
    tokenizer = AutoTokenizer.from_pretrained(GENERATION_MODEL)

    model = AutoModelForCausalLM.from_pretrained(
        GENERATION_MODEL,
        torch_dtype="auto",
        device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()

    return tokenizer, model


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def location_key(metadata: dict[str, Any]) -> tuple:
    file_type = metadata.get("file_type")

    if file_type == "pdf":
        return (
            metadata.get("source"),
            "page",
            metadata.get("page"),
        )

    if file_type == "docx":
        return (
            metadata.get("source"),
            "paragraph",
            metadata.get("paragraph"),
        )

    if file_type == "csv":
        return (
            metadata.get("source"),
            "rows",
            metadata.get("row_start"),
            metadata.get("row_end"),
        )

    return (
        metadata.get("source"),
        "chunk",
        metadata.get("chunk_id"),
    )


def source_label(metadata: dict[str, Any]) -> str:
    source = metadata.get("source", "Unknown source")
    file_type = metadata.get("file_type")

    if file_type == "pdf":
        return f"{source} — page {metadata.get('page', '?')}"

    if file_type == "docx":
        section = metadata.get("section")
        paragraph = metadata.get("paragraph", "?")

        if section:
            return (
                f"{source} — section '{section}', "
                f"paragraph {paragraph}"
            )

        return f"{source} — paragraph {paragraph}"

    if file_type == "csv":
        return (
            f"{source} — sampled rows "
            f"{metadata.get('row_start', '?')}–"
            f"{metadata.get('row_end', '?')}"
        )

    return f"{source} — chunk {metadata.get('chunk_id', '?')}"


def retrieve(
    question: str,
    course: str,
    bundle: ArtifactBundle,
    embedding_model: SentenceTransformer,
) -> list[dict[str, Any]]:
    question = clean_text(question)

    query_vector = embedding_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    index = bundle.indexes[course]
    local_to_global = bundle.maps[course]

    requested_candidates = min(CANDIDATE_K, index.ntotal)
    scores, local_indices = index.search(
        query_vector,
        requested_candidates,
    )

    results: list[dict[str, Any]] = []
    used_locations: set[tuple] = set()

    for score, local_index in zip(scores[0], local_indices[0]):
        if local_index < 0:
            continue

        global_index = local_to_global[int(local_index)]
        chunk = bundle.chunks[global_index]

        text = clean_text(chunk["text"])
        metadata = chunk["metadata"]

        if len(text.split()) < MIN_CHUNK_WORDS:
            continue

        key = location_key(metadata)

        if key in used_locations:
            continue

        used_locations.add(key)

        results.append(
            {
                "text": text,
                "metadata": metadata,
                "score": float(score),
            }
        )

        if len(results) == TOP_K:
            break

    return results


def build_messages(
    question: str,
    course: str,
    results: list[dict[str, Any]],
) -> list[dict[str, str]]:
    passages = []

    for number, result in enumerate(results, start=1):
        passages.append(
            f"Passage {number}:\n{result['text']}"
        )

    context = "\n\n".join(passages)

    system_message = (
        "You are a university course assistant. "
        "Answer only from the supplied course passages. "
        "Write a clear, self-contained answer in two to four complete sentences. "
        "State the definition first and then explain its purpose or importance. "
        "Do not mention the retrieval process, passage numbers, or outside knowledge."
    )

    user_message = (
        f"Course: {course}\n"
        f"Question: {question}\n\n"
        f"Course passages:\n{context}"
    )

    return [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message},
    ]


@torch.inference_mode()
def generate_answer(
    question: str,
    course: str,
    results: list[dict[str, Any]],
) -> str:
    tokenizer, model = load_generation_model()
    messages = build_messages(question, course, results)

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1800,
    )

    model_device = next(model.parameters()).device
    inputs = {
        key: value.to(model_device)
        for key, value in inputs.items()
    }

    generated_ids = model.generate(
        **inputs,
        max_new_tokens=220,
        do_sample=False,
        repetition_penalty=1.05,
        no_repeat_ngram_size=3,
        pad_token_id=tokenizer.eos_token_id,
    )

    new_tokens = generated_ids[:, inputs["input_ids"].shape[1]:]

    answer = tokenizer.batch_decode(
        new_tokens,
        skip_special_tokens=True,
    )[0].strip()

    return clean_text(answer)


def extractive_fallback(
    question: str,
    results: list[dict[str, Any]],
) -> str:
    question_terms = {
        term.lower()
        for term in re.findall(r"[A-Za-z][A-Za-z0-9_-]+", question)
        if len(term) > 2
    }

    candidates: list[tuple[float, str]] = []
    seen: set[str] = set()

    for rank, result in enumerate(results):
        sentences = re.split(
            r"(?<=[.!?])\s+",
            clean_text(result["text"]),
        )

        for position, sentence in enumerate(sentences):
            sentence = sentence.strip(" •-")

            if len(sentence.split()) < 7:
                continue

            key = sentence.lower()

            if key in seen:
                continue

            seen.add(key)

            sentence_terms = {
                term.lower()
                for term in re.findall(
                    r"[A-Za-z][A-Za-z0-9_-]+",
                    sentence,
                )
                if len(term) > 2
            }

            overlap = len(question_terms & sentence_terms)

            score = (
                overlap * 4
                + result["score"] * 3
                - rank * 0.25
                - position * 0.02
            )
            candidates.append((score, sentence))

    candidates.sort(reverse=True, key=lambda item: item[0])

    selected = [sentence for _, sentence in candidates[:3]]

    if selected:
        return " ".join(selected)

    return results[0]["text"] if results else NO_ANSWER_MESSAGE


def answer_question(
    question: str,
    course: str,
    use_llm: bool,
) -> tuple[str, list[dict[str, Any]]]:
    bundle = load_artifacts()

    embedding_model_name = bundle.config.get(
        "embedding_model",
        DEFAULT_EMBEDDING_MODEL,
    )
    embedding_model = load_embedding_model(embedding_model_name)

    results = retrieve(
        question=question,
        course=course,
        bundle=bundle,
        embedding_model=embedding_model,
    )

    if not results or results[0]["score"] < MIN_SCORE:
        return NO_ANSWER_MESSAGE, results

    if use_llm:
        try:
            answer = generate_answer(question, course, results)

            if len(answer.split()) >= 12:
                return answer, results
        except Exception as exc:
            st.warning(
                "The local language model could not generate an answer. "
                f"Using a grounded fallback instead. Details: {exc}"
            )

    return extractive_fallback(question, results), results


def initialize_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []


st.set_page_config(
    page_title="Course Q&A RAG",
    page_icon="🎓",
    layout="wide",
)

initialize_state()

st.title("🎓 Standard Course Q&A RAG System")
st.caption(
    "Ask questions using only the indexed MIT course materials."
)

with st.sidebar:
    st.header("Settings")

    selected_course = st.selectbox(
        "Select course",
        list(COURSE_TO_SLUG.keys()),
    )

    use_llm = st.checkbox(
        "Use Qwen2.5 local LLM",
        value=True,
        help=(
            "The first use downloads the model. "
            "Disable it to use the fast extractive fallback."
        ),
    )

    st.divider()

    if torch.cuda.is_available():
        st.success(
            f"GPU detected: {torch.cuda.get_device_name(0)}"
        )
    else:
        st.info(
            "No CUDA GPU detected. The app will use the CPU."
        )

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("Sources"):
                for source in message["sources"]:
                    st.markdown(f"- {source}")

        if message.get("passages"):
            with st.expander("Retrieved passages"):
                for item in message["passages"]:
                    st.markdown(
                        f"**{source_label(item['metadata'])}** "
                        f"— score `{item['score']:.3f}`"
                    )
                    st.write(item["text"])

question = st.chat_input(
    f"Ask a question about {selected_course}..."
)

if question:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving course content and generating the answer..."):
            answer, passages = answer_question(
                question=question,
                course=selected_course,
                use_llm=use_llm,
            )

        st.markdown(answer)

        source_list = [
            source_label(item["metadata"])
            for item in passages
        ]

        if source_list:
            with st.expander("Sources"):
                for source in source_list:
                    st.markdown(f"- {source}")

        if passages:
            with st.expander("Retrieved passages"):
                for item in passages:
                    st.markdown(
                        f"**{source_label(item['metadata'])}** "
                        f"— score `{item['score']:.3f}`"
                    )
                    st.write(item["text"])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "sources": source_list,
            "passages": passages,
        }
    )
