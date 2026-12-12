# Streamlit app image. Pass Anthropic credentials at run time; never bake them in:
#   docker run -p 8501:8501 -e ANTHROPIC_API_KEY ragrecruiter
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 HF_HOME=/app/.hf
LABEL org.opencontainers.image.source="https://github.com/swamilalit/RAGforRecruiter" \
      org.opencontainers.image.licenses="MIT"
WORKDIR /app
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[app]"
# Download the embedding model at build time so containers start without network access.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
COPY app ./app
COPY data ./data
RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address", "0.0.0.0", "--server.port", "8501"]
