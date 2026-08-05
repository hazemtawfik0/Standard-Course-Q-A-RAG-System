from sentence_transformers import SentenceTransformer
from transformers import AutoModelForCausalLM, AutoTokenizer

EMBEDDING_MODEL = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"
GENERATION_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

print("Downloading embedding model...")
SentenceTransformer(EMBEDDING_MODEL)

print("Downloading tokenizer...")
AutoTokenizer.from_pretrained(GENERATION_MODEL)

print("Downloading generation model...")
AutoModelForCausalLM.from_pretrained(
    GENERATION_MODEL,
    torch_dtype="auto",
    low_cpu_mem_usage=True,
)

print("Both models are downloaded and cached.")
