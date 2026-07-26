FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir \
    numpy pandas redis python-dotenv structlog

COPY simulator/ ./simulator/
COPY data/ ./data/

CMD ["python", "simulator/generate_transactions.py"]
