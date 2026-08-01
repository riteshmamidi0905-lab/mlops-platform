FROM python:3.11-slim
WORKDIR /app
COPY . /app
# Install with the metrics extra so /metrics serves Prometheus format.
RUN pip install --no-cache-dir -e ".[metrics]"
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import httpx,sys; sys.exit(0 if httpx.get('http://localhost:8000/health').status_code==200 else 1)"

# docker-compose trains a model then runs `mlops serve`. Running the image
# directly serves whatever registry is mounted at ./workspace/registry_store.
CMD ["sh", "-c", "python -m mlops.cli --root /app/workspace train && python -m mlops.cli --root /app/workspace serve --port 8000"]
