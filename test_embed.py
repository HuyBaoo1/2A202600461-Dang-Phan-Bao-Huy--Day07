from src.embeddings import LocalEmbedder

# Khởi tạo embedder
embedder = LocalEmbedder()

# In tên mô hình đang sử dụng
print(f"Backend: {embedder._backend_name}")

# Chạy thử một chuỗi văn bản và in ra độ dài vector (thường là 384 hoặc 768)
vector = embedder("embedding smoke test")
print(f"Vector Length: {len(vector)}")