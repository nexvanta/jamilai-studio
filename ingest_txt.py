import chromadb
import ollama

EMBED_MODEL = "nomic-embed-text"
DB_PATH = "./chroma_db"
COLLECTION_NAME = "pdf_docs"

client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_or_create_collection(name=COLLECTION_NAME)

with open("company_info.txt", "r", encoding="utf-8") as f:
    text = f.read()

# ছোট চাঙ্কে ভাগ করা
chunks = [c.strip() for c in text.split("\n\n") if c.strip()]

for i, chunk in enumerate(chunks):
    emb = ollama.embeddings(model=EMBED_MODEL, prompt=chunk)["embedding"]
    collection.add(
        ids=[f"company_info_{i}"],
        embeddings=[emb],
        documents=[chunk],
        metadatas=[{"source": "company_info.txt", "page": i + 1}]
    )

print(f"Done! Total chunks in ChromaDB: {collection.count()}")