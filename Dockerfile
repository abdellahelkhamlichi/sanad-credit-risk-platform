FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .
COPY configs ./configs
COPY sql ./sql
COPY data/reference ./data/reference
COPY artifacts/evidence ./artifacts/evidence
COPY artifacts/models ./artifacts/models
RUN useradd --create-home app && chown -R app /app
USER app
ENV SANAD_HOME=/app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["sanad", "serve"]
