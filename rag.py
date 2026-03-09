from llama_cpp import Llama
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# ---------------------------
# 1. Load LLM
# ---------------------------

llm = Llama.from_pretrained(
    repo_id="Qwen/Qwen2.5-Coder-3B-Instruct-GGUF",
    filename="qwen2.5-coder-3b-instruct-q4_0.gguf",
    n_ctx=2048,
    n_gpu_layers=20,
    n_threads=4,
    n_batch=512,
    verbose=False
)

# ---------------------------
# 2. Parse HTML Specs
# ---------------------------

with open("aorus.html", "r", encoding="utf-8") as f:
    soup = BeautifulSoup(f, "html.parser")

slides = soup.select(".swiper-slide")

spec_titles = [
    t.get_text(strip=True)
    for t in soup.select(".spec-title")
]

models = [
    "AORUS MASTER 16 BZH",
    "AORUS MASTER 16 BYH",
    "AORUS MASTER 16 BXH"
]

kb = {}

for model, slide in zip(models, slides):

    specs = {}

    rows = slide.select(".spec-item-list")

    for cell in rows:

        idx = int(cell["data-spec-row"])

        spec_name = spec_titles[idx]

        value = cell.get_text(" ", strip=True)

        specs[spec_name] = value

    kb[model] = specs


# ---------------------------
# 3. Build KB Chunks
# ---------------------------

chunks = []

for model, specs in kb.items():

    for spec, value in specs.items():

        chunk = f"{model} | {spec}: {value}"

        chunks.append(chunk)


# ---------------------------
# 4. Embedding Model
# ---------------------------

embed_model = SentenceTransformer(
    "intfloat/multilingual-e5-small"
)

embeddings = embed_model.encode(
    chunks,
    normalize_embeddings=True
)


# ---------------------------
# 5. FAISS Index
# ---------------------------

dim = embeddings.shape[1]

index = faiss.IndexFlatIP(dim)

index.add(np.array(embeddings))


# ---------------------------
# 6. Retrieval
# ---------------------------

def retrieve(query, k=3):

    q_emb = embed_model.encode(
        [query],
        normalize_embeddings=True
    )

    scores, ids = index.search(q_emb, k)

    return [chunks[i] for i in ids[0]]


# ---------------------------
# 7. Prompt Builder
# ---------------------------

def build_prompt(context, question):

    return f"""
You are a laptop specification assistant.

Answer the question using ONLY the specs provided.
If comparing models, clearly describe the differences.

Specs:
{context}

Question:
{question}

Answer:
"""


# ---------------------------
# 8. Ask Function (Streaming)
# ---------------------------

def ask(question, max_tokens=128):

    context_chunks = retrieve(question)

    context = "\n".join(context_chunks)

    prompt = build_prompt(context, question)

    buffer = ""

    for chunk in llm(
        prompt,
        stream=True,
        max_tokens=max_tokens
    ):

        text = chunk["choices"][0]["text"]

        buffer += text

        if text.endswith(("。", "！", "？", ".", "!", "?")):
            print(buffer, end="", flush=True)
            buffer = ""

    if buffer:
        print(buffer, end="", flush=True)