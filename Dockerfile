FROM python:3.12-slim-bookworm

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py index.html ./
COPY models/ ./models/
COPY artifacts/veri_dagilim_raporu.json ./artifacts/veri_dagilim_raporu.json

RUN mkdir -p /app/checkpoints

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
