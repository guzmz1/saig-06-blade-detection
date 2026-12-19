FROM python:3.12-slim

WORKDIR /app

# System dependencies for OpenCV & font rendering
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ ./backend/
COPY frontend/dist/ ./frontend/dist/
COPY models/ ./models/
COPY dataset/ ./dataset/
COPY results/ ./results/
COPY evaluate.py .

RUN mkdir -p data/uploads data/crops data/annotated

EXPOSE 8006

ENV PYTHONUNBUFFERED=1
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8006"]
