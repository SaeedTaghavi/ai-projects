FROM python:3.12-slim
ENV PYRIGHT_PYTHON_IGNORE_WARNINGS=1
# The Node binary that Pyright downloads needs libatomic, which the slim image lacks.
RUN apt-get update && apt-get install -y --no-install-recommends libatomic1 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir pyright==1.1.414 && pyright --version
WORKDIR /work
