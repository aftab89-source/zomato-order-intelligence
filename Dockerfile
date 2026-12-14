# Slim Python base
FROM python:3.12-slim

WORKDIR /app

# Fixed cache location for Hugging Face models inside the image
ENV HF_HOME=/app/hf_cache

# Install requirements first, so Docker caches this slow layer
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Download all models at build time
RUN python -c "\
from sentence_transformers import SentenceTransformer, CrossEncoder; \
from transformers import AutoTokenizer, AutoModelForCausalLM; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2'); \
AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct'); \
AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-0.5B-Instruct')"

# Models are inside the image, so don't contact the HF Hub at runtime
ENV HF_HUB_OFFLINE=1

# Copy the code and the saved models
COPY src/ ./src/
COPY app/ ./app/
COPY mlops/ ./mlops/
COPY models/ ./models/
COPY data/ ./data/
COPY guardrails/ ./guardrails/
COPY prompts/ ./prompts/
COPY chroma_db/ ./chroma_db/

ENV PYTHONPATH=/app/src:/app

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
