"""Central configuration. Every value can be overridden with an environment variable or .env file."""
import os
from dotenv import load_dotenv

load_dotenv()


def get_setting(name: str, default: str = "") -> str:
    return os.getenv(name, default)


def _int(name: str, default: int) -> int:
    return int(get_setting(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(get_setting(name, str(default)))


# --- LLM providers -----------------------------------------------------------
# LLM_PROVIDER = none | azure | ollama
LLM_PROVIDER = get_setting("LLM_PROVIDER", "none").lower()
LLM_TEMPERATURE = _float("LLM_TEMPERATURE", 0.1)
AZURE_OPENAI_ENDPOINT = get_setting("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_KEY = get_setting("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_API_VERSION = get_setting("AZURE_OPENAI_API_VERSION", "2024-10-21")
AZURE_OPENAI_DEPLOYMENT = get_setting("AZURE_OPENAI_DEPLOYMENT")
AZURE_OPENAI_EMBEDDING_DEPLOYMENT = get_setting("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
OLLAMA_BASE_URL = get_setting("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = get_setting("OLLAMA_MODEL", "llama3.2")
OLLAMA_EMBEDDING_MODEL = get_setting("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")

# --- Embeddings ----------------------------------------------------------------
# EMBEDDING_PROVIDER = huggingface | ollama | azure | hash
# "hash" is a dependency-free lexical embedding for offline demos and tests.
EMBEDDING_PROVIDER = get_setting("EMBEDDING_PROVIDER", "huggingface").lower()
EMBEDDING_MODEL = get_setting("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# --- RAG -----------------------------------------------------------------------
CHROMA_PATH = get_setting("CHROMA_PATH", "./data/chroma")
COLLECTION_NAME = get_setting("COLLECTION_NAME", "enterpriseiq")
CHUNK_SIZE = _int("CHUNK_SIZE", 900)
CHUNK_OVERLAP = _int("CHUNK_OVERLAP", 150)
TOP_K = _int("TOP_K", 4)
# Chunks scoring below this cosine relevance (0..1) are treated as non-evidence.
# Lexical hash vectors score lower than semantic models, so they get a lower default.
MIN_RELEVANCE = _float("MIN_RELEVANCE", 0.05 if EMBEDDING_PROVIDER == "hash" else 0.2)
MAX_UPLOAD_MB = _int("MAX_UPLOAD_MB", 15)

# --- Agent / tool calling --------------------------------------------------------
AGENT_MAX_ITERATIONS = _int("AGENT_MAX_ITERATIONS", 4)

# --- Workflows -------------------------------------------------------------------
WORKFLOW_DB_PATH = get_setting("WORKFLOW_DB_PATH", "./data/workflows.db")
N8N_WEBHOOK_URL = get_setting("N8N_WEBHOOK_URL")
POWER_AUTOMATE_WEBHOOK_URL = get_setting("POWER_AUTOMATE_WEBHOOK_URL")
DATAVERSE_URL = get_setting("DATAVERSE_URL").rstrip("/")
DATAVERSE_ENTITY_SET = get_setting("DATAVERSE_ENTITY_SET", "cr_requests")
DATAVERSE_ACCESS_TOKEN = get_setting("DATAVERSE_ACCESS_TOKEN")
