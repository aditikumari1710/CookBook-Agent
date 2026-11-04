
import json
import configparser
from pathlib import Path

from fastembed import TextEmbedding, SparseTextEmbedding
from qdrant_client import QdrantClient, models


# ============================================================
# 1. LOAD CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_DIR / "config.properties"

config = configparser.ConfigParser()

if not config.read(CONFIG_PATH):
    raise FileNotFoundError(
        f"Could not find config.properties at {CONFIG_PATH}"
    )

settings = config["EMBEDDING"]

TOP_N = settings.getint("TOP_N", fallback=3)
DIM = settings.getint("DIM", fallback=384)

DENSE_MODEL = settings.get(
    "DENSE_MODEL",
    fallback="BAAI/bge-small-en-v1.5"
)

SPARSE_MODEL = settings.get(
    "SPARSE_MODEL",
    fallback="prithivida/Splade_PP_en_v1"
)

BASE_DIR_PROJ = Path(
    settings.get("BASE_DIR_PROJ", str(PROJECT_DIR)).strip()
)

if not BASE_DIR_PROJ.is_absolute():
    BASE_DIR_PROJ = (PROJECT_DIR / BASE_DIR_PROJ).resolve()

BASE_DIR = Path(
    settings.get("BASE_DIR", "outputs/llm_pipeline").strip()
)

if not BASE_DIR.is_absolute():
    BASE_DIR = (BASE_DIR_PROJ / BASE_DIR).resolve()

VECTOR_DB_PATH = Path(
    settings.get("VECTOR_DB_PATH", "recipes_vector_store").strip()
)

if not VECTOR_DB_PATH.is_absolute():
    VECTOR_DB_PATH = (BASE_DIR_PROJ / VECTOR_DB_PATH).resolve()

# Collection names must match the retrieval graph.
DENSE_COLLECTION = settings.get(
    "DENSE_COLLECTION", "recipe_dense"
).strip()

SPARSE_COLLECTION = settings.get(
    "SPARSE_COLLECTION", "recipe_chunks_sparse"
).strip()

RECIPE_DIR = BASE_DIR / "individual_recipes"
CHUNK_DIR = BASE_DIR / "individual_chunks"

print(f"Project directory: {PROJECT_DIR}")
print(f"Input/output directory: {BASE_DIR}")
print(f"Recipe directory: {RECIPE_DIR}")
print(f"Chunk directory: {CHUNK_DIR}")
print(f"Qdrant database path: {VECTOR_DB_PATH}")
print(f"Dense collection: {DENSE_COLLECTION}")
print(f"Sparse collection: {SPARSE_COLLECTION}")
print(f"Dense model: {DENSE_MODEL}")
print(f"Sparse model: {SPARSE_MODEL}")
print(f"Vector dimension: {DIM}")


# ============================================================
# 2. VALIDATE INPUT DIRECTORIES
# ============================================================

if not RECIPE_DIR.is_dir():
    raise FileNotFoundError(
        f"Recipe directory does not exist: {RECIPE_DIR}"
    )

if not CHUNK_DIR.is_dir():
    raise FileNotFoundError(
        f"Chunk directory does not exist: {CHUNK_DIR}"
    )

recipe_files = sorted(RECIPE_DIR.glob("*.json"))
chunk_files = sorted(CHUNK_DIR.glob("*.json"))

if not recipe_files:
    raise FileNotFoundError(
        f"No recipe JSON files found in {RECIPE_DIR}"
    )

if not chunk_files:
    raise FileNotFoundError(
        f"No chunk JSON files found in {CHUNK_DIR}"
    )


# ============================================================
# 3. LOAD FREE LOCAL EMBEDDING MODELS
# ============================================================

print("\nLoading dense embedding model...")

dense_model = TextEmbedding(
    model_name=DENSE_MODEL
)

print("\nLoading sparse embedding model...")

sparse_model = SparseTextEmbedding(
    model_name=SPARSE_MODEL
)


# ============================================================
# 4. CONNECT TO QDRANT
# ============================================================

VECTOR_DB_PATH.mkdir(parents=True, exist_ok=True)

client = QdrantClient(
    path=str(VECTOR_DB_PATH)
)

try:
    # ========================================================
    # 5. RECREATE ONLY THE TWO TARGET COLLECTIONS
    # ========================================================

    # This rebuilds these collections and deletes their old data.
    # It does not delete the entire Qdrant database directory.

    for collection_name in {
        DENSE_COLLECTION,
        SPARSE_COLLECTION,
    }:
        if client.collection_exists(collection_name):
            client.delete_collection(collection_name)
            print(f"Deleted old collection: {collection_name}")

    # Dense collection: complete recipes
    client.create_collection(
        collection_name=DENSE_COLLECTION,
        vectors_config=models.VectorParams(
            size=DIM,
            distance=models.Distance.COSINE,
        ),
    )

    # Sparse collection: individual chunks
    client.create_collection(
        collection_name=SPARSE_COLLECTION,
        vectors_config={},
        sparse_vectors_config={
            "sparse": models.SparseVectorParams()
        },
    )

    '''
    You can provide an HNSW configuration when creating the dense collection:
    client.create_collection(
    collection_name=DENSE_COLLECTION,
    vectors_config=models.VectorParams(
        size=DIM,
        distance=models.Distance.COSINE,
    ),
    hnsw_config=models.HnswConfigDiff(
        m=16,
        ef_construct=100,
    ),
     )
    m = how many connections a node can maintain.
    ef_construct = how broadly it searches for good connections while building the index.
    '''

    # ========================================================
    # 6. DENSE EMBEDDINGS FOR INDIVIDUAL RECIPES
    # ========================================================

    print("\nGenerating dense recipe embeddings...")

    recipe_points = []

    for index, file_path in enumerate(recipe_files, start=1):

        with file_path.open("r", encoding="utf-8") as file:
            recipe = json.load(file)

        data = recipe["data_chunks"]
        metadata = recipe.get("metadata", {})

        title = str(data.get("title", ""))
        ingredients = str(data.get("ingredients", ""))
        steps = str(data.get("steps", ""))

        text = (
            f"Recipe: {title}\n"
            f"Ingredients: {ingredients}\n"
            f"Steps: {steps}"
        )

        embedding = list(
            dense_model.embed([text])
        )[0].tolist()

        if len(embedding) != DIM:
            raise ValueError(
                f"{file_path.name}: expected {DIM} dimensions, "
                f"received {len(embedding)}"
            )

        recipe_points.append(
            models.PointStruct(
                id=index,
                vector=embedding,
                payload={
                    "record_type": "recipe",
                    "title": title,
                    "ingredients": ingredients,
                    "steps": steps,
                    "text": text,
                    "metadata": metadata,
                    "source_file": file_path.name,
                },
            )
        )
'''
client.upload_points(), 
Qdrant stores them and manages index construction and maintenance. 
The index may be built or updated asynchronously depending on configuration and collection size.
'''
    client.upload_points(
        collection_name=DENSE_COLLECTION,
        points=recipe_points,
        batch_size=64,
        wait=True,
    )

    print(
        f"Stored {len(recipe_points)} dense recipe vectors "
        f"in '{DENSE_COLLECTION}'."
    )

    # ========================================================
    # 7. SPARSE EMBEDDINGS FOR INDIVIDUAL CHUNKS
    # ========================================================

    print("\nGenerating sparse chunk embeddings...")

    chunk_points = []

    for index, file_path in enumerate(chunk_files, start=1):

        with file_path.open("r", encoding="utf-8") as file:
            chunk = json.load(file)

        title = str(chunk.get("title", ""))
        content = str(chunk.get("content", ""))

        text = (
            f"Title: {title}\n"
            f"Content: {content}"
        )

        sparse_embedding = list(
            sparse_model.embed([text])
        )[0]

        chunk_points.append(
            models.PointStruct(
                id=index,
                vector={
                    "sparse": models.SparseVector(
                        indices=[
                            int(i)
                            for i in sparse_embedding.indices
                        ],
                        values=[
                            float(v)
                            for v in sparse_embedding.values
                        ],
                    )
                },
                payload={
                    "record_type": "chunk",
                    "title": title,
                    "content": content,
                    "text": text,
                    "chunk_type": chunk.get("chunk_type"),
                    "page_start": chunk.get("page_start"),
                    "page_end": chunk.get("page_end"),
                    "source_file": file_path.name,
                },
            )
        )

    client.upload_points(
        collection_name=SPARSE_COLLECTION,
        points=chunk_points,
        batch_size=64,
        wait=True,
    )

    print(
        f"Stored {len(chunk_points)} sparse chunk vectors "
        f"in '{SPARSE_COLLECTION}'."
    )

    # ========================================================
    # 8. VERIFY COLLECTIONS
    # ========================================================

    print("\nQdrant collection verification:")

    for collection_name in [
        DENSE_COLLECTION,
        SPARSE_COLLECTION,
    ]:
        info = client.get_collection(collection_name)

        print(
            f"{collection_name}: "
            f"{info.points_count} points"
        )

    print("\nIndexing completed successfully.")
    print(f"Persistent Qdrant path: {VECTOR_DB_PATH}")

finally:
    client.close()
