# Slim Python base
FROM python:3.12-slim

WORKDIR /app

# Install requirements BEFORE copying the code, so Docker caches this slow layer
# CPU-only torch keeps the image small
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Copy the code and the saved models
COPY src/ ./src/
COPY app/ ./app/
COPY mlops/ ./mlops/
COPY models/ ./models/
COPY data/ ./data/
COPY guardrails/ ./guardrails/
COPY prompts/ ./prompts/

ENV PYTHONPATH=/app/src:/app

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
