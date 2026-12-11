import os
from dotenv import load_dotenv

load_dotenv()

def get_setting(name: str, default: str = "") -> str:
    return os.getenv(name, default)

LLM_PROVIDER = get_setting("LLM_PROVIDER", "none").lower()
AZURE_OPENAI_ENDPOINT = get_setting("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_KEY = get_setting("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_API_VERSION = get_setting("AZURE_OPENAI_API_VERSION", "2024-10-21")
AZURE_OPENAI_DEPLOYMENT = get_setting("AZURE_OPENAI_DEPLOYMENT")
OLLAMA_BASE_URL = get_setting("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = get_setting("OLLAMA_MODEL", "llama3.2")
CHROMA_PATH = get_setting("CHROMA_PATH", "./data/chroma")
COLLECTION_NAME = get_setting("COLLECTION_NAME", "enterpriseiq")
EMBEDDING_MODEL = get_setting("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE = int(get_setting("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(get_setting("CHUNK_OVERLAP", "150"))
TOP_K = int(get_setting("TOP_K", "4"))
POWER_AUTOMATE_WEBHOOK_URL = get_setting("POWER_AUTOMATE_WEBHOOK_URL")
DATAVERSE_URL = get_setting("DATAVERSE_URL").rstrip("/")
DATAVERSE_ENTITY_SET = get_setting("DATAVERSE_ENTITY_SET", "cr_requests")
DATAVERSE_ACCESS_TOKEN = get_setting("DATAVERSE_ACCESS_TOKEN")
