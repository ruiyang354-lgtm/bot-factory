FROM python:3.11-slim

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY pyproject.toml ./
RUN pip install --no-cache-dir -e ".[dev]" && pip install psycopg2-binary

# Application
COPY src/ ./src/
COPY .env.example ./
COPY README.md ./

EXPOSE 8000

CMD ["python", "-m", "src.main"]
