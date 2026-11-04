
import json
import re
import time
import unicodedata
from pathlib import Path

from groq import APIConnectionError, RateLimitError
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from pydantic import BaseModel, Field, ValidationError

from model import get_model


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path(r"D:\Projects\cookbook_project\Data")
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

BASE_DIR = Path("outputs")
TRADITIONAL_DIR = BASE_DIR / "traditional_nlp"
LLM_DIR = BASE_DIR / "llm_pipeline"

MAX_ATTEMPTS = 4
RETRY_DELAY = 8
LLM_WINDOW_SIZE = 3
LLM_WINDOW_OVERLAP = 1


# ============================================================
# 1. OUTPUT SCHEMAS
# ============================================================

class DataChunks(BaseModel):
    title: str
    ingredients: str
    steps: str


class MetaData(BaseModel):
    page_number: int
    level_of_flavour: str = Field(
        description="Very Low, Low, Medium, High, or Very High"
    )
    source: str
    flavour: str = Field(
        description="Spicy, Sweet, Salty, Sour, or Bitter"
    )


class Recipe(BaseModel):
    data_chunks: DataChunks
    metadata: MetaData


class RecipeExtraction(BaseModel):
    recipes: list[Recipe] = Field(default_factory=list)


# ============================================================
# 2. LOAD PDF
# ============================================================

def load_data():
    """Load every supported file in DATA_DIR, including nested folders."""
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Data directory not found: {DATA_DIR}")

    files = sorted(
        path for path in DATA_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise FileNotFoundError(
            f"No PDF, TXT, or MD files found under: {DATA_DIR}"
        )

    all_docs = []
    for file_path in files:
        print(f"Reading: {file_path.relative_to(DATA_DIR)}")
        if file_path.suffix.lower() == ".pdf":
            loader = PyMuPDFLoader(str(file_path))
        else:
            loader = TextLoader(str(file_path), encoding="utf-8")

        docs = loader.load()
        for doc in docs:
            # Keep stable source identity and page information for downstream output.
            doc.metadata["source_file"] = file_path.name
            doc.metadata["source_path"] = str(file_path)
            if file_path.suffix.lower() != ".pdf":
                doc.metadata["page"] = 0
        all_docs.extend(docs)
        print(f"  Loaded {len(docs)} page(s)/document(s)")

    print(f"\nTotal files loaded: {len(files)}")
    print(f"Total pages/documents loaded: {len(all_docs)}")
    return all_docs


# ============================================================
# 3. TRADITIONAL PYTHON CLEANING
# ============================================================

def clean_text(text: str) -> str:
    if not text:
        return ""

    text = unicodedata.normalize("NFKC", text)

    text = "".join(
        char for char in text
        if char in "\n\t" or char.isprintable()
    )

    # Join words split by a hyphen across lines.
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\S\n]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def combine_pages(docs):
    return "\n".join(
        f"\n--- PAGE {i} ---\n{doc.page_content}"
        for i, doc in enumerate(docs, start=1)
    )


def save_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temp_path.replace(path)


# ============================================================
# 4. TRADITIONAL DYNAMIC RECIPE DETECTION
# ============================================================

def find_recipe_sections(text: str):
    """
    Find recipe headings dynamically.

    A heading is identified when a title line is immediately followed
    by a line beginning with 'Serves'. No recipe-title list is required.
    """
    pattern = re.compile(
        r"(?m)^(?P<title>[^\n]+)\n"
        r"[ \t]*Serves\b[^\n]*"
    )

    matches = []

    for match in pattern.finditer(text):
        title = match.group("title").strip()

        if (
            not title
            or title.startswith("--- PAGE")
            or title.upper() in {
                "INGREDIENTS", "METHOD", "CONTENTS"
            }
        ):
            continue

        preceding_markers = list(re.finditer(
            r"--- SOURCE: (.*?) \| PAGE: (\d+) ---", text[:match.start()]
        ))
        marker = preceding_markers[-1] if preceding_markers else None
        matches.append({
            "title": title,
            "start": match.start(),
            "source_file": marker.group(1) if marker else None,
            "source_page": int(marker.group(2)) if marker else None,
        })

    chunks = []

    for index, item in enumerate(matches):
        end = (
            matches[index + 1]["start"]
            if index + 1 < len(matches)
            else len(text)
        )

        content = text[item["start"]:end].strip()

        page_matches = list(
            re.finditer(r"--- SOURCE: (.*?) \| PAGE: (\d+) ---", content)
        )

        page_start = item.get("source_page")
        page_end = int(page_matches[-1].group(2)) if page_matches else page_start
        source_file = item.get("source_file")

        chunks.append({
            "chunk_id": f"traditional_{index + 1:04d}",
            "title": item["title"],
            "content": content,
            "chunk_type": "recipe",
            "page_start": page_start,
            "page_end": page_end,
            "source_file": source_file,
        })

    return chunks


def run_traditional_pipeline(docs):
    print("\n========== TRADITIONAL NLP PIPELINE ==========")

    cleaned_pages = []

    for doc in docs:
        cleaned_pages.append(clean_text(doc.page_content))

    combined_text = "\n".join(
        f"\n--- SOURCE: {doc.metadata.get('source_file', 'unknown')} | PAGE: {int(doc.metadata.get('page', 0)) + 1} ---\n{page}"
        for doc, page in zip(docs, cleaned_pages)
    )

    save_text(
        TRADITIONAL_DIR / "cleaned_text.txt",
        combined_text,
    )

    chunks = find_recipe_sections(combined_text)

    save_json(
        TRADITIONAL_DIR / "chunks.json",
        {"chunks": chunks},
    )

    save_json(
        TRADITIONAL_DIR / "recipe_sections.json",
        {
            "recipes": [
                {
                    "title": chunk["title"],
                    "content": chunk["content"],
                    "page_start": chunk["page_start"],
                    "page_end": chunk["page_end"],
                    "source_file": chunk.get("source_file"),
                }
                for chunk in chunks
            ]
        },
    )

    # Save each chunk individually.
    chunk_dir = TRADITIONAL_DIR / "individual_chunks"

    for chunk in chunks:
        save_json(
            chunk_dir / f"{chunk['chunk_id']}.json",
            chunk,
        )

    print(f"Detected recipe sections: {len(chunks)}")
    print(f"Output directory: {TRADITIONAL_DIR.resolve()}")

    return chunks


# ============================================================
# 5. LLM REQUEST AND JSON HELPERS
# ============================================================

def invoke_with_retry(llm, prompt, attempts=MAX_ATTEMPTS):
    for attempt in range(1, attempts + 1):
        try:
            response = llm.invoke(prompt)
            content = getattr(response, "content", response)

            if not isinstance(content, str):
                raise TypeError("Expected string model response.")

            return content

        except (RateLimitError, APIConnectionError):
            if attempt == attempts:
                raise

            wait = RETRY_DELAY * attempt
            print(f"Temporary API error; retrying in {wait}s...")
            time.sleep(wait)

    raise RuntimeError("Model request failed.")


def parse_json_response(raw_text):
    """
    Parse a JSON object returned by the LLM.
    JSON mode should be enabled in model.py when supported.
    """
    text = raw_text.strip()

    # Tolerate accidental Markdown fences.
    text = re.sub(
        r"^```(?:json)?\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\s*```\s*$", "", text)

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end < start:
        raise ValueError("No JSON object found.")

    return json.loads(text[start:end + 1])


# ============================================================
# 6. LLM-ASSISTED CLEANING
# ============================================================

def llm_clean_page(llm, page_text, page_no):
    prompt = f"""
You are cleaning text extracted from a cookbook PDF.

Clean obvious extraction noise while preserving the source content.

Return ONLY valid JSON:
{{
  "cleaned_text": "cleaned page text"
}}

Rules:
- Preserve every recipe title, ingredient, quantity and instruction.
- Preserve the original ordering.
- Repair obvious OCR mistakes only when the intended text is clear.
- Remove repeated decorative bullets or isolated OCR artefacts.
- Do not summarize or rewrite the recipes.
- Do not invent missing content.
- Preserve headings such as INGREDIENTS and METHOD.
- Return an empty string only if the supplied page is empty.
- Escape newline characters and quotation marks correctly in JSON.

Page number: {page_no}

SOURCE TEXT:
{page_text}
"""

    raw = invoke_with_retry(llm, prompt)
    data = parse_json_response(raw)

    cleaned = data.get("cleaned_text")

    if not isinstance(cleaned, str):
        raise ValueError("LLM did not return cleaned_text as a string.")

    return cleaned


def run_llm_cleaning(llm, docs):
    cleaned_pages = []
    failed_pages = []

    for index, doc in enumerate(docs, start=1):
        source_file = doc.metadata.get("source_file", "unknown")
        page_number = int(doc.metadata.get("page", 0)) + 1
        print(f"LLM cleaning {source_file} | page/document {page_number} ({index}/{len(docs)})...")

        try:
            cleaned = llm_clean_page(llm, doc.page_content, page_number)
            cleaned_pages.append({
                "source_file": source_file,
                "source_path": doc.metadata.get("source_path", ""),
                "page_number": page_number,
                "text": cleaned,
            })
        except Exception as error:
            print(f"LLM cleaning failed for {source_file}, page {page_number}: {error}")
            cleaned_pages.append({
                "source_file": source_file,
                "source_path": doc.metadata.get("source_path", ""),
                "page_number": page_number,
                "text": doc.page_content,
            })
            failed_pages.append({
                "source_file": source_file,
                "page_number": page_number,
                "stage": "cleaning",
                "error": str(error),
            })
        time.sleep(1)

    save_json(LLM_DIR / "cleaned_pages.json", {"pages": cleaned_pages})
    combined = "\n".join(
        f"\n--- SOURCE: {page['source_file']} | PAGE: {page['page_number']} ---\n{page['text']}"
        for page in cleaned_pages
    )
    save_text(LLM_DIR / "cleaned_text.txt", combined)
    return cleaned_pages, failed_pages


# ============================================================
# 7. LLM-ASSISTED RECIPE EXTRACTION + SEMANTIC CHUNKING
# ============================================================

def llm_extract_window(llm, pages):
    page_text = "\n\n".join(
        f"--- SOURCE: {page['source_file']} | PAGE: {page['page_number']} ---\n{page['text']}"
        for page in pages
    )

    prompt = """
You are a dynamic cookbook extraction and semantic chunking system.

The input contains multiple consecutive cookbook pages.
Discover recipe titles from the content itself. Do not use a predefined
list of titles.

Return ONLY valid JSON with this structure:
{
  "recipes": [
    {
      "data_chunks": {
        "title": "Recipe title",
        "ingredients": "Ingredients and quantities",
        "steps": "Cooking instructions"
      },
      "metadata": {
        "page_number": 1,
        "level_of_flavour": "Medium",
        "source": "source filename - Page 1",
        "flavour": "Spicy"
      }
    }
  ],
  "chunks": [
    {
      "title": "Recipe or section title",
      "content": "Self-contained text for retrieval",
      "chunk_type": "ingredients",
      "page_start": 1,
      "page_end": 2
    }
  ]
}

Rules:
- Extract only recipes supported by the supplied text.
- A contents page containing titles alone is not a recipe.
- Do not invent ingredients, quantities, or cooking instructions.
- Keep a recipe's title, ingredients and steps together where possible.
- A recipe may continue onto the next page; combine its available content.
- Do not merge two different recipes.
- Do not create duplicate recipe records within this response.
- Create semantic chunks suitable for a cookbook RAG system.
- Useful chunk types include recipe, ingredients, steps, and other.
- Keep chunks focused and sufficiently self-contained.
- page_number, page_start and page_end must be integers.
- Use the first page containing the recipe title as page_number.
- The source metadata must include the exact source filename and page number shown in the input.
- Do not combine content from different source files into one recipe.
- level_of_flavour must be Very Low, Low, Medium, High, or Very High.
- flavour must be Spicy, Sweet, Salty, Sour, or Bitter.
- When flavour is unclear, use a reasonable label without changing
  the recipe text.
- If no recipes are present, return an empty recipes list.
- Return JSON only, without Markdown fences.

INPUT PAGES:
""" + page_text

    raw = invoke_with_retry(llm, prompt)
    data = parse_json_response(raw)

    if not isinstance(data.get("recipes", []), list):
        raise ValueError("'recipes' must be a JSON list.")

    if not isinstance(data.get("chunks", []), list):
        raise ValueError("'chunks' must be a JSON list.")

    return data


def normalize_title(title):
    return re.sub(r"\s+", " ", title.strip().lower())


def merge_recipe_records(records):
    """
    Deduplicate recipe records from overlapping windows.
    Merge distinct ingredients and steps rather than keeping only
    the first partial version.
    """
    merged = {}

    for record in records:
        recipe = Recipe.model_validate(record)
        key = normalize_title(recipe.data_chunks.title)

        if key not in merged:
            merged[key] = recipe
            continue

        existing = merged[key]

        for field in ("ingredients", "steps"):
            old_text = getattr(existing.data_chunks, field).strip()
            new_text = getattr(recipe.data_chunks, field).strip()

            if new_text and new_text not in old_text:
                if old_text:
                    setattr(
                        existing.data_chunks,
                        field,
                        old_text + "\n" + new_text,
                    )
                else:
                    setattr(
                        existing.data_chunks,
                        field,
                        new_text,
                    )

        # Keep the earliest reported page number.
        existing.metadata.page_number = min(
            existing.metadata.page_number,
            recipe.metadata.page_number,
        )

    return [
        recipe.model_dump(mode="json")
        for recipe in merged.values()
    ]


def run_llm_pipeline(docs):
    print("\n========== LLM-ASSISTED PIPELINE ==========")

    LLM_DIR.mkdir(parents=True, exist_ok=True)

    llm = get_model()

    # Stage A: LLM cleaning.
    pages, failed_pages = run_llm_cleaning(llm, docs)

    # Stage B: overlapping page windows for cross-page recipes.
    # A three-page window with one-page overlap provides context
    # when recipes continue across page boundaries.
    # Make windows independently for each source file so context never crosses files.
    pages_by_source = {}
    for page in pages:
        pages_by_source.setdefault(page["source_file"], []).append(page)

    windows = []
    for source_file, source_pages in pages_by_source.items():
        start = 0
        while start < len(source_pages):
            window = source_pages[start:start + LLM_WINDOW_SIZE]
            windows.append(window)
            if start + LLM_WINDOW_SIZE >= len(source_pages):
                break
            start += LLM_WINDOW_SIZE - LLM_WINDOW_OVERLAP

    all_recipe_records = []
    all_chunks = []

    for window_no, window in enumerate(windows, start=1):
        first_page = window[0]["page_number"]
        last_page = window[-1]["page_number"]
        source_file = window[0]["source_file"]
        source_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(source_file).stem)

        output_file = (
            LLM_DIR / "windows"
            / f"{source_slug}_window_{first_page:03d}_{last_page:03d}.json"
        )

        print(
            f"LLM extraction window {window_no}/{len(windows)} "
            f"({source_file}, pages {first_page}-{last_page})..."
        )

        try:
            # Reuse previously saved valid window results.
            if output_file.exists():
                try:
                    data = json.loads(
                        output_file.read_text(encoding="utf-8")
                    )
                except json.JSONDecodeError:
                    data = llm_extract_window(llm, window)
                    save_json(output_file, data)
            else:
                data = llm_extract_window(llm, window)
                save_json(output_file, data)

            # Validate recipe records before collecting them.
            for record in data.get("recipes", []):
                # Add reliable source provenance from the window, regardless of model formatting.
                record.setdefault("metadata", {})
                record["metadata"]["source"] = (
                    f"{source_file} - Page {record['metadata'].get('page_number', first_page)}"
                )
                recipe = Recipe.model_validate(record)
                all_recipe_records.append(recipe.model_dump(mode="json"))

            for chunk in data.get("chunks", []):
                if (
                    isinstance(chunk.get("title"), str)
                    and isinstance(chunk.get("content"), str)
                    and chunk["content"].strip()
                ):
                    chunk["source_file"] = source_file
                    all_chunks.append(chunk)

        except Exception as error:
            print(f"Window {first_page}-{last_page} failed: {error}")

            failed_pages.append({
                "source_file": source_file,
                "page_number": first_page,
                "page_end": last_page,
                "stage": "llm_extraction_and_chunking",
                "error": str(error),
            })

        time.sleep(1)

        # Save intermediate progress.
        save_json(
            LLM_DIR / "raw_recipe_records.json",
            {"recipes": all_recipe_records},
        )
        save_json(
            LLM_DIR / "raw_chunks.json",
            {"chunks": all_chunks},
        )

    # Deduplicate recipes returned by overlapping windows.
    recipes = merge_recipe_records(all_recipe_records)

    # Deduplicate identical chunks.
    unique_chunks = []
    seen_chunks = set()

    for chunk in all_chunks:
        key = (
            chunk.get("source_file", "unknown"),
            normalize_title(chunk["title"]),
            re.sub(r"\s+", " ", chunk["content"]).strip().lower(),
        )

        if key not in seen_chunks:
            seen_chunks.add(key)
            unique_chunks.append(chunk)

    # Save final structured results.
    save_json(
        LLM_DIR / "recipes.json",
        {"recipes": recipes},
    )

    save_json(
        LLM_DIR / "chunks.json",
        {"chunks": unique_chunks},
    )

    save_json(
        LLM_DIR / "failed_pages.json",
        {"failures": failed_pages},
    )

    # Save individual recipe and chunk files.
    for index, recipe in enumerate(recipes, start=1):
        source_slug = re.sub(
            r"[^A-Za-z0-9_-]+", "_", recipe["metadata"].get("source", "recipe")
        )[:70]
        save_json(
            LLM_DIR / "individual_recipes" / f"recipe_{index:04d}_{source_slug}.json",
            recipe,
        )

    for index, chunk in enumerate(unique_chunks, start=1):
        save_json(
            LLM_DIR / "individual_chunks" / f"chunk_{index:04d}.json",
            chunk,
        )

    print(f"LLM recipes: {len(recipes)}")
    print(f"LLM semantic chunks: {len(unique_chunks)}")
    print(f"Output directory: {LLM_DIR.resolve()}")

    return recipes, unique_chunks


# ============================================================
# 8. RUN BOTH PIPELINES
# ============================================================

if __name__ == "__main__":
    documents = load_data()

    # Pipeline A: traditional NLP and rule-based chunking.
    traditional_chunks = run_traditional_pipeline(documents)

    # Pipeline B: LLM cleaning, extraction, and semantic chunking.
    llm_recipes, llm_chunks = run_llm_pipeline(documents)

    print("\n========== FINAL COMPARISON ==========")
    print(f"Traditional chunks: {len(traditional_chunks)}")
    print(f"LLM structured recipes: {len(llm_recipes)}")
    print(f"LLM semantic chunks: {len(llm_chunks)}")
    print("Both outputs are saved under the outputs/ directory.")
    

    
   