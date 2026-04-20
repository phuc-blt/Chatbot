import os
import pandas as pd
import numpy as np
import faiss
import pickle
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import torch

class KnowledgeBuilder:
    def __init__(self,
                 embed_model_name="dangvantuan/vietnamese-embedding",
                 output_dir="knowledge",
                 device=None):
        """
        Class để tạo FAISS index và lưu dữ liệu embedding
        """
        self.embed_model_name = embed_model_name
        self.output_dir = output_dir
        # Nếu user truyền device thì dùng, nếu không thì detect
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        print(f"✅ Using device: {self.device}")
        print("🔍 Loading embedding model...")
        # SentenceTransformer chấp nhận device string
        self.embedder = SentenceTransformer(embed_model_name, device=self.device)

        # Tạo thư mục nếu chưa có
        os.makedirs(output_dir, exist_ok=True)

    def chunk_text(self, text, chunk_size=512, overlap=64, max_total_chars=10000):
        """
        Cắt văn bản dài thành các đoạn nhỏ hơn (để dễ embedding).
        Giới hạn max_total_chars để tránh vòng lặp quá lâu với 1 dòng cực dài.
        """
        if not isinstance(text, str):
            text = str(text)
        text = text.strip().replace("\n", " ")
        if len(text) > max_total_chars:
            text = text[:max_total_chars]

        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            if chunk.strip():
                chunks.append(chunk.strip())
            start += chunk_size - overlap
        return chunks

    def build_index(self, data_dir="data", csv_file="data.csv", batch_size=64):
        """
        Đọc file CSV, tạo embedding và lưu FAISS index + metadata
        """
        csv_path = os.path.join(data_dir, csv_file)
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"❌ Không tìm thấy file CSV: {csv_path}")

        # Đọc CSV
        df = pd.read_csv(csv_path)
        print(f"📂 Đã load {len(df)} dòng từ {csv_path}")

        # ---- Clean column names: strip whitespace và chuẩn hóa
        original_columns = list(df.columns)
        cleaned_map = {col: col.strip() for col in original_columns}
        # rename df in-place to stripped names
        df.rename(columns=cleaned_map, inplace=True)
        cols = [c.strip().lower() for c in df.columns]

        # Tìm cột question/answer (không phân biệt hoa thường)
        question_col = None
        answer_col = None
        content_col = None
        for c in df.columns:
            cl = c.strip().lower()
            if cl == "question":
                question_col = c
            if cl == "answer":
                answer_col = c
            if cl in ("content", "text", "context"):
                content_col = c

        if question_col and answer_col:
            mode = "qa"
            print(f"ℹ️ Sử dụng cột: Question='{question_col}', Answer='{answer_col}'")
        elif content_col:
            mode = "content"
            print(f"ℹ️ Không thấy cặp Question/Answer — dùng cột nội dung '{content_col}'")
        else:
            raise ValueError(f"❌ Cần có cột 'Question' & 'Answer' hoặc 1 cột nội dung (Content/Text/Context). CSV hiện có: {list(df.columns)}")

        # Chuẩn bị chunk list
        chunks = []
        srcs = []

        if mode == "qa":
            for _, row in tqdm(df.iterrows(), total=len(df), desc="🔹 Chunking Q/A"):
                q = str(row.get(question_col, "")).strip()
                a = str(row.get(answer_col, "")).strip()
                if not q and not a:
                    continue
                content = f"Câu hỏi: {q}\nCâu trả lời: {a}"
                cks = self.chunk_text(content)
                for ck in cks:
                    chunks.append(ck)
                    srcs.append({"type": "qa", "question": q, "source_row": _.__int__() if hasattr(_, '__int__') else int(_)} )
        else:  # content mode
            for _, row in tqdm(df.iterrows(), total=len(df), desc="🔹 Chunking Content"):
                text = str(row.get(content_col, "")).strip()
                if not text:
                    continue
                cks = self.chunk_text(text)
                for ck in cks:
                    chunks.append(ck)
                    srcs.append({"type": "content", "source_row": _.__int__() if hasattr(_, '__int__') else int(_)} )

        if not chunks:
            print("⚠️ Không có đoạn văn hợp lệ để embedding.")
            return

        print(f"🧩 Tổng số đoạn văn cần embedding: {len(chunks)}")

        # ===== EMBEDDING theo batch nhỏ để tránh OOM/treo =====
        embeddings_list = []
        for i in tqdm(range(0, len(chunks), batch_size), desc="⚙️ Embedding batches"):
            batch_texts = chunks[i:i+batch_size]
            batch_embeds = self.embedder.encode(batch_texts, convert_to_numpy=True, normalize_embeddings=True)
            embeddings_list.append(batch_embeds)

        embeddings = np.vstack(embeddings_list).astype("float32")

        # ===== FAISS INDEX =====
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)

        # ===== SAVE INDEX & METADATA =====
        index_path = os.path.join(self.output_dir, "rag_index.faiss")
        meta_path = os.path.join(self.output_dir, "rag_knowledge.pkl")

        faiss.write_index(index, index_path)
        metadata = {"chunks": chunks, "sources": srcs, "original_columns": list(df.columns)}
        with open(meta_path, "wb") as f:
            pickle.dump(metadata, f)

        print(f"✅ Đã lưu FAISS index: {index_path}")
        print(f"✅ Đã lưu metadata: {meta_path}")
        print("🎉 Hoàn tất xây dựng knowledge base!")

if __name__ == "__main__":
    # Chỉnh đường dẫn nếu cần
    data_dir = "/workspace/phucnt/chatbot3/data"
    csv_file = "data.csv"

    kb = KnowledgeBuilder(
        embed_model_name="dangvantuan/vietnamese-embedding",
        output_dir="knowledge"
    )
    kb.build_index(data_dir=data_dir, csv_file=csv_file, batch_size=64)
