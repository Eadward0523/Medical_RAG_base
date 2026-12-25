import argparse
import os
from pathlib import Path
from time import perf_counter

os.environ["USE_HUB_KERNELS"] = "0"

import chromadb
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

from embedding import retrieve_relevant_resources

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "test.jsonl"
DB_PATH = ROOT / "vector_db"
COLLECTION_NAME = "jsonl_embeddings"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # must match the model used to build the database
MODEL_ID = "medicalai/ClinicalGPT-R1-Qwen-7B-EN-preview"
SEED = 0
# ClinicalGPT keeps generating unrelated text after closing its answer
STOP_STRINGS = ["</Final Response>"]


def build_prompt(data):
    """The prompt from `test`, used word for word by both systems."""
    return f"{data['context']}\n\nPlease provide a detailed and comprehensive diagnostic analysis of this medical record, and give the diagnostic results.\n"


def build_rag_prompt(prompt, sources):
    """Put the retrieved cases in front of the unchanged prompt."""
    cases = "\n\n".join(
        f"[Case {i}]\n{source['context']}\nDiagnosis: {source['diagnosis']}"
        for i, source in enumerate(sources, 1)
    )
    return (
        "Below are reference cases from other, already diagnosed patients. "
        "Use them only as background knowledge.\n\n"
        f"{cases}\n\n"
        "[End of reference cases]\n\n"
        "Now diagnose the following new patient. Do not list or summarize the reference cases.\n\n"
        f"{prompt}"
    )


def retrieve_sources(data, k):
    """Return the k most similar cases, closest first, excluding the patient's own record."""
    client = chromadb.PersistentClient(path=str(DB_PATH))
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except chromadb.errors.NotFoundError as e:
        raise RuntimeError("Vector database not built yet; run model/embedding.py first.") from e

    # On the CPU, to leave GPU memory for the LLM
    embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")

    # The database also contains the query patient, whose entry includes the correct
    # diagnosis. Fetch one extra result so k remain after dropping it.
    distances, ids = retrieve_relevant_resources(data["context"], collection, embedder, k + 1)
    query_id = str(data["qid"])
    hits = [(i, d) for i, d in zip(ids, distances) if i != query_id][:k]

    # collection.get() doesn't keep the ranking, so look records up by ID
    records = collection.get(ids=[i for i, _ in hits])
    by_id = {
        i: (doc, meta)
        for i, doc, meta in zip(records["ids"], records["documents"] or [], records["metadatas"] or [])
    }
    return [
        {"id": i, "distance": d, "context": by_id[i][0], "diagnosis": by_id[i][1]["diagnosis"]}
        for i, d in hits
    ]


def load_clinical_gpt():
    """Load ClinicalGPT with the settings used in `test`."""
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, device_map="auto", quantization_config=bnb_config, use_kernels=False
    )
    return tokenizer, model


def generate(tokenizer, model, prompt, max_new_tokens):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    # The chat template already adds the special tokens
    inputs = tokenizer([text], return_tensors="pt", add_special_tokens=False).to(model.device)
    set_seed(SEED)
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True,
            stop_strings=STOP_STRINGS,
            tokenizer=tokenizer,
        )
    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    if len(new_tokens) >= max_new_tokens:
        answer += f"\n\n[Cut off at {max_new_tokens} tokens]"
    return answer


def timed_generate(tokenizer, model, prompt, max_new_tokens):
    """Return (answer, seconds taken)."""
    start = perf_counter()
    answer = generate(tokenizer, model, prompt, max_new_tokens)
    return answer, perf_counter() - start


def print_section(title, body):
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}\n{body}")


def main():
    parser = argparse.ArgumentParser(description="Compare baseline and RAG diagnoses.")
    parser.add_argument("--row", type=int, default=1, help="row of data/test.jsonl to diagnose")
    parser.add_argument("--k", type=int, default=5, help="number of sources to retrieve")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    args = parser.parse_args()

    data = pd.read_json(DATA_PATH, lines=True).iloc[args.row]
    prompt = build_prompt(data)

    sources = retrieve_sources(data, args.k)

    tokenizer, model = load_clinical_gpt()
    baseline_answer, baseline_seconds = timed_generate(tokenizer, model, prompt, args.max_new_tokens)
    rag_answer, rag_seconds = timed_generate(
        tokenizer, model, build_rag_prompt(prompt, sources), args.max_new_tokens
    )

    print_section(f"PATIENT {data['qid']}", data["context"])
    print_section(
        "RETRIEVED SOURCES (lower distance = more similar)",
        "\n".join(f"{s['id']}  distance {s['distance']:.3f}  {s['diagnosis']}" for s in sources),
    )
    print_section(f"SYSTEM 1: {MODEL_ID}, no retrieval ({baseline_seconds:.0f}s)", baseline_answer)
    print_section(f"SYSTEM 2: {MODEL_ID} + {len(sources)} sources ({rag_seconds:.0f}s)", rag_answer)
    print_section("RECORDED DIAGNOSIS", data["diagnosis"])


if __name__ == "__main__":
    main()
