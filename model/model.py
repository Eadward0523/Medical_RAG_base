import chromadb
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.utils.import_utils import is_flash_attn_2_available
from transformers import BitsAndBytesConfig

def load_model(model_id, use_quantization_config):
    if use_quantization_config and not torch.cuda.is_available():
        raise RuntimeError("4-bit CUDA quantization requires a CUDA-enabled GPU.")

    quantization_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        if use_quantization_config
        else None
    )

    if torch.cuda.is_available() and (
        is_flash_attn_2_available()
        and torch.cuda.get_device_capability(0)[0] >= 8
    ):
        attn_implementation = "flash_attention_2"
    else:
        attn_implementation = "sdpa"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    llm_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        quantization_config=quantization_config,
        device_map="auto" if torch.cuda.is_available() else None,
        attn_implementation=attn_implementation,
    )

    print(f"[INFO] Using attention implementation: {attn_implementation}")
    return tokenizer, llm_model


def choose_model_config():
    """Pick a Gemma model that fits the GPU. Returns (model_id, use_quantization_config)."""
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled GPU is required.")

    gpu_memory_bytes = torch.cuda.get_device_properties(0).total_memory
    gpu_memory_gb = round(gpu_memory_bytes / (2**30))

    if gpu_memory_gb < 5.1:
        print(f"Your available GPU memory is {gpu_memory_gb}GB, you may not have enough memory to run Gemma 2B even in 4-bit precision.")
        return "google/gemma-2b-it", True
    elif gpu_memory_gb < 8.1:
        print(f"GPU memory: {gpu_memory_gb} | Recommended model: Gemma 2B in 4-bit precision.")
        return "google/gemma-2b-it", True
    elif gpu_memory_gb < 19.0:
        print(f"GPU memory: {gpu_memory_gb} | Recommended model: Gemma 2B in float16 or Gemma 7B in 4-bit precision.")
        return "google/gemma-2b-it", False
    else:
        print(f"GPU memory: {gpu_memory_gb} | Recommend model: Gemma 7B in 4-bit or float16 precision.")
        return "google/gemma-7b-it", False


if __name__ == "__main__":
    model_id, use_quantization_config = choose_model_config()
    print(f"use_quantization_config set to: {use_quantization_config}")
    print(f"model_id set to: {model_id}")

    # Load the model
    tokenizer, llm_model = load_model(model_id, use_quantization_config)
