import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

from flask import Flask, request, jsonify
from flask_cors import CORS
import fitz
import os
from transformers import pipeline
from sentence_transformers import SentenceTransformer, util
import torch

app = Flask(__name__)
CORS(app)

PDF_FOLDER = r"E:\AAI_PROJECT\pdfs"  # <-- Change to your folder path
all_chunks = []  # Stores (chunk_text, filename, page_num)

# Load extractive QA model
print("Loading QA model...")
qa_pipeline = pipeline(
    "question-answering",
    model="distilbert-base-cased-distilled-squad"
)
print("QA model loaded successfully.")

# Load embedding model for semantic search
print("Loading embedding model...")
embed_model = SentenceTransformer('all-MiniLM-L6-v2')
print("Embedding model loaded successfully.")

def chunk_text(text, max_words=300):  # smaller chunks for QA
    words = text.split()
    return [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]

def extract_text_from_pdfs():
    global all_chunks
    all_chunks = []
    for filename in os.listdir(PDF_FOLDER):
        if filename.lower().endswith(".pdf"):
            pdf_path = os.path.join(PDF_FOLDER, filename)
            try:
                doc = fitz.open(pdf_path)
                for page_num, page in enumerate(doc, start=1):
                    page_text = page.get_text()
                    chunks = chunk_text(page_text)
                    for chunk in chunks:
                        all_chunks.append((chunk, filename, page_num))
                print(f"Loaded {len(chunks)} chunks from {filename}")
            except Exception as e:
                print(f"Error reading {filename}: {e}")
    print(f"Total chunks loaded: {len(all_chunks)}")

def get_most_relevant_pdf(question, top_k_pdfs=1):
    """Find the most relevant PDF(s) to question using semantic search"""
    if not all_chunks:
        return []
    question_emb = embed_model.encode(question, convert_to_tensor=True)
    # Build a mapping: filename -> [chunk_texts]
    file_chunks = {}
    for chunk, filename, _ in all_chunks:
        file_chunks.setdefault(filename, []).append(chunk)
    # For each file, compute maximum semantic similarity among its chunks
    file_scores = []
    for filename, chunks in file_chunks.items():
        chunk_embs = embed_model.encode(chunks, convert_to_tensor=True)
        cos_scores = util.cos_sim(question_emb, chunk_embs)[0]
        best_score = torch.max(cos_scores).item()
        file_scores.append((best_score, filename))
    file_scores.sort(reverse=True)
    most_relevant = [f for _, f in file_scores[:top_k_pdfs]]
    return most_relevant

def find_relevant_chunks_from_files(question, selected_files, top_k=15):
    """Semantic search restricted to given files"""
    if not all_chunks:
        return []
    restricted_chunks = [(chunk, f, page) for chunk, f, page in all_chunks if f in selected_files]
    if not restricted_chunks:
        return []
    question_emb = embed_model.encode(question, convert_to_tensor=True)
    chunk_texts = [chunk for chunk, _, _ in restricted_chunks]
    chunk_embs = embed_model.encode(chunk_texts, convert_to_tensor=True)
    cos_scores = util.cos_sim(question_emb, chunk_embs)[0]
    top_results = torch.topk(cos_scores, k=min(top_k, len(chunk_texts)))
    top_chunks = []
    for idx in top_results.indices:
        top_chunks.append(restricted_chunks[idx])
    return top_chunks

@app.route("/load_pdfs", methods=["GET"])
def load_pdfs():
    extract_text_from_pdfs()
    return jsonify({"message": f"PDFs loaded successfully. Total chunks: {len(all_chunks)}"})

@app.route("/ask", methods=["POST"])
def ask_question():
    data = request.json
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"answer": "No question provided.", "files": [], "score": 0})
    if not all_chunks:
        return jsonify({"answer": "No PDFs loaded.", "files": [], "score": 0})

    # Step 1: identify most relevant PDF
    most_relevant_pdfs = get_most_relevant_pdf(question, top_k_pdfs=1)
    if not most_relevant_pdfs:
        return jsonify({"answer": "No relevant PDF found.", "files": [], "score": 0})

    # Step 2: get top relevant chunks ONLY from the most relevant PDF(s)
    top_chunks = find_relevant_chunks_from_files(question, most_relevant_pdfs, top_k=15)
    if not top_chunks:
        return jsonify({"answer": "No relevant chunks found in selected PDF.", "files": most_relevant_pdfs, "score": 0})

    candidate_answers = []
    for chunk, filename, page_num in top_chunks:
        try:
            result = qa_pipeline(question=question, context=chunk)
            if result['answer'].strip() != "":
                candidate_answers.append({
                    "answer": result["answer"],
                    "score": result["score"],
                    "file": filename,
                    "page": page_num
                })
        except Exception as e:
            print(f"Error processing chunk: {e}")

    if not candidate_answers:
        return jsonify({"answer": "No relevant answer found.", "files": most_relevant_pdfs, "score": 0})

    candidate_answers.sort(key=lambda x: x["score"], reverse=True)
    top_answers = candidate_answers[:10]
    combined_answer = " ".join([a["answer"] for a in top_answers if a["answer"].strip() != ""])
    combined_answer = combined_answer if combined_answer.strip() != "" else "No relevant answer found."

    best_info = top_answers[0]
    score = round(best_info["score"], 3)
    filename = best_info["file"]
    page = best_info["page"]

    print(f"[DEBUG] Question: {question}")
    print(f"[DEBUG] Combined Answer: {combined_answer}")
    print(f"[DEBUG] Source: {filename} | Page: {page} | Score: {score}")

    return jsonify({
        "answer": combined_answer,
        "file": filename,
        "page": page,
        "score": score
    })

if __name__ == "__main__":
    extract_text_from_pdfs()
    app.run(host="127.0.0.1", port=5000, debug=True)
