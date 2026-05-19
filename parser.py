import fitz
from sentence_transformers import SentenceTransformer
import chromadb
from pathlib import Path
import requests




model = SentenceTransformer("allenai/specter2_base", device = "cuda")


def chunk_text(text, chunk_size = 1750, overlap = 100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks

# def parse_pdf(path):
#     doc = fitz.open(path)
#     metadata = {k: v for k, v in doc.metadata.items() if v is not None}
#     metadata["paper_id"] = Path(path).stem
#     chunks = []
#     for page in doc:
#         text = page.get_text()
#         for page_chunk in chunk_text(text):
#             chunks.append({"text": page_chunk, "page": page.number})
#     return chunks,metadata


def parse_pdf(path):
    xml = requests.post("http://localhost:8070/api/processFulltextDocument",
                         files = {"input": open(path, "rb")},
                                  data={
                                    "consolidateHeader": "1",
                                    "consolidateCitations": "1",
                                    "teiCoordinates": ["s", "ref", "biblStruct", "head"],
                                    "segmentSentences": "1"
                                    }
                        )
    return xml


def embed_chunks(chunks):
    texts = [chunk["text"] for chunk in chunks]
    embedded_chunks = model.encode(texts, batch_size=32, show_progress_bar=True)
    return embedded_chunks


def store_chunks(embedded_chunks, chunks, metadata):
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection("papers")
    ids = [f"{metadata['paper_id']}_chunk_{i}" for i in range(len(chunks))]
    texts = [chunk["text"] for chunk in chunks]
    metadatas = []
    for chunk in chunks:
        entry = {"page": chunk["page"]}
        entry.update(metadata)
        metadatas.append(entry)
        collection.upsert(documents = texts,
                    embeddings = embedded_chunks.tolist(),
                    ids= ids,
                    metadatas= metadatas
                    )


if __name__ == "__main__":
    parse_pdf("test123.pdf")
