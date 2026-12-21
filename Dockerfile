FROM python:3.12-slim
WORKDIR /app
COPY safe_rag.py .
ENTRYPOINT ["python", "safe_rag.py"]
