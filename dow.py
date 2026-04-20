import os
import re
import pickle
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

class Knowledge:
    def __init__(self,
                 embed_model_name="dangvantuan/vietnamese-embedding",
                 index_dir="index"):
        """
        Knowledge embedding và lưu file FAISS + metadata
        """
        self.embedder = SentenceTransformer(embed_model_name)
        self.index_dir = index_dir
        self.index_path = os.path.join(index_dir, "rag_index.faiss")
        self.meta_path = os.path.join(index_dir, "knowlege.pkl")
        self.index = None
        self.metadata = None

    @staticmethod
    def clean_text(text: str) -> str:
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    @staticmethod
    def chunk_text(text, max_len=500, overlap=50):
        """
        Chia văn bản dài thành các chunk nhỏ để embedding
        """
        chunks = []
        start = 0
        text = text.strip()
        while start < len(text):
            end = min(start + max_len, len(text))
            chunk = text[start:end].strip()
            if len(chunk) > 30:
                chunks.append(chunk)
            start = end - overlap
            if start < 0:
                start = 0
        return chunks

    def build_index(self, data_dir="data"):
        """
        Build FAISS index từ các file CSV hoặc TXT trong data_dir
        """
        txt_chunks = []
        txt_sources = []

        for root, _, files in os.walk(data_dir):
            for file in files:
                file_path = os.path.join(root, file)
                try:
                    if file.lower().endswith(".csv"):
                        df = pd.read_csv(file_path, encoding="utf-8")
                        df.columns = [c.strip().lower() for c in df.columns]
                        if "question" in df.columns and "answer" in df.columns:
                            df["combined"] = df["question"].fillna("") + " " + df["answer"].fillna("")
                        elif "content" in df.columns:
                            df["combined"] = df["content"].fillna("")
                        else:
                            continue
                        texts = df["combined"].dropna().tolist()
                    elif file.lower().endswith(".txt"):
                        with open(file_path, "r", encoding="utf-8") as f:
                            texts = [line.strip() for line in f.readlines() if line.strip()]
                    else:
                        continue

                    for t in texts:
                        t = self.clean_text(t)
                        chunks = self.chunk_text(t)
                        txt_chunks.extend(chunks)
                        txt_sources.extend([file_path]*len(chunks))
                except Exception as e:
                    print(f"❌ Lỗi đọc file {file_path}: {e}")

        if not txt_chunks:
            raise RuntimeError("Không có dữ liệu để tạo index.")

        print(f"🧠 Encode {len(txt_chunks)} chunks ...")
        embeddings = self.embedder.encode(txt_chunks, convert_to_numpy=True, normalize_embeddings=True)

        # Build FAISS index
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

        # Tạo thư mục lưu nếu chưa tồn tại
        os.makedirs(self.index_dir, exist_ok=True)

        # Lưu FAISS index
        faiss.write_index(self.index, self.index_path)
        print(f"💾 Lưu FAISS index tại {self.index_path}")

        # Lưu metadata (chunk + nguồn)
        self.metadata = {"chunks": txt_chunks, "sources": txt_sources}
        with open(self.meta_path, "wb") as f:
            pickle.dump(self.metadata, f)
        print(f"💾 Lưu metadata tại {self.meta_path}")

if __name__ == "__main__":
    knowledge = Knowledge(
        embed_model_name="dangvantuan/vietnamese-embedding",
        index_dir="index"
    )
    knowledge.build_index(data_dir="data")
    print("🎉 Build index hoàn tất!")
