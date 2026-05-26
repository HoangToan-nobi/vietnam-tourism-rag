from pathlib import Path

# =========================
# ROOT
# =========================

ROOT_DIR = Path(__file__).resolve().parent

# =========================
# DATA
# =========================

DATA_DIR = ROOT_DIR / "data"

SEED_DIR = DATA_DIR / "seeds"

RAW_DIR = DATA_DIR / "raw"

RAW_PROVINCES_DIR = RAW_DIR / "provinces"
RAW_ATTRACTIONS_DIR = RAW_DIR / "attractions"
RAW_CUISINE_DIR = RAW_DIR / "cuisine"
RAW_HISTORICAL_DIR = RAW_DIR / "historical_sites"
RAW_CULTURE_DIR = RAW_DIR / "culture_festivals"
RAW_ACCOMMODATIONS_DIR = RAW_DIR / "accommodations"
RAW_GUIDES_DIR = RAW_DIR / "travel_guides"

PROCESSED_DIR = DATA_DIR / "processed"

DOCUMENTS_PATH = PROCESSED_DIR / "documents.jsonl"
CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
METADATA_PATH = PROCESSED_DIR / "metadata.jsonl"

TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"

# =========================
# VECTOR STORE
# =========================

VECTOR_STORE_DIR = ROOT_DIR / "vector_store"

FAISS_INDEX_PATH = VECTOR_STORE_DIR / "faiss.index"
CHUNKS_PKL_PATH = VECTOR_STORE_DIR / "chunks.pkl"

# =========================
# MODELS
# =========================

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RETRIEVAL_EMBEDDING_DEVICE = "cpu"
EMBEDDING_LOCAL_FILES_ONLY = True

#GENERATION_MODEL_NAME = "google/flan-t5-base"
#GENERATION_MODEL_NAME = "meta-llama/Llama-3.2-1B-Instruct"
GENERATION_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"

# =========================
# CHUNKING
# =========================

CHUNK_SIZE = 900
CHUNK_OVERLAP = 180

# =========================
# RETRIEVAL
# =========================

TOP_K = 5
SEARCH_CANDIDATES = 12
RRF_K = 60
CONTEXT_TOP_K = 4
CONTEXT_MAX_CHARS = 700
RETRIEVAL_SNIPPET_MAX_CHARS = 320

# =========================
# CRAWLER
# =========================

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) "
        "AppleWebKit/537.36 "
        "(KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}

TIMEOUT = 30

SLEEP_TIME = 1

# =========================
# GENERATION
# =========================

GENERATION_MAX_INPUT_TOKENS = 1536
GENERATION_MAX_NEW_TOKENS = 96
ENABLE_EXTRACTIVE_FALLBACK = True
ENABLE_LLM_GENERATION = False
GENERATION_DEVICE = "cpu"

# =========================
# FILE MAP
# =========================

PROCESSED_DOCUMENTS_DIR = (
    PROCESSED_DIR / "documents"
)

SEED_FILE_MAPPING = {
    "provinces_north.csv": {
        "category": "province",
        "output_dir": RAW_PROVINCES_DIR,
    },
    "attractions_north.csv": {
        "category": "attraction",
        "output_dir": RAW_ATTRACTIONS_DIR,
    },
    "cuisine_north.csv": {
        "category": "cuisine",
        "output_dir": RAW_CUISINE_DIR,
    },
    "historical_sites_north.csv": {
        "category": "historical_site",
        "output_dir": RAW_HISTORICAL_DIR,
    },
    "culture_festivals_north.csv": {
        "category": "culture_festival",
        "output_dir": RAW_CULTURE_DIR,
    },
    "accommodations_north.csv": {
        "category": "accommodation",
        "output_dir": RAW_ACCOMMODATIONS_DIR,
    },
    "travel_guides_north.csv": {
        "category": "travel_guide",
        "output_dir": RAW_GUIDES_DIR,
    },
}
PROCESSED_CHUNKS_DIR = (
    PROCESSED_DIR / "chunks"
)

PROCESSED_METADATA_DIR = (
    PROCESSED_DIR / "metadata"
)
