FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY dashboard/ ./dashboard/
COPY monitoring/ ./monitoring/
COPY scoring_service/db.py ./scoring_service/db.py
RUN touch scoring_service/__init__.py monitoring/__init__.py

EXPOSE 8501
CMD ["streamlit", "run", "dashboard/streamlit_app.py", \
     "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
