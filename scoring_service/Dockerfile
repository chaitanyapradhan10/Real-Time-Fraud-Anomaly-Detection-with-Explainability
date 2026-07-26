FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY scoring_service/ ./scoring_service/
COPY monitoring/ ./monitoring/
COPY models/ ./models/

# Ensure packages are importable
RUN touch scoring_service/__init__.py monitoring/__init__.py

EXPOSE 8000
CMD ["uvicorn", "scoring_service.app:app", "--host", "0.0.0.0", "--port", "8000"]
