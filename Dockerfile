# Two images from one set of pinned packages, so training and serving cannot differ.
# Adapted from the SageMaker AI workshop (see NOTICE.md).
FROM python:3.12-slim AS base
WORKDIR /opt/program
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COPY src/features.py .

# Prepares data, trains and evaluates. The pipeline chooses the script for each step.
FROM base AS training
COPY src/prepare.py src/train.py src/evaluate.py src/gate.py src/gate.json ./

FROM base AS serving
COPY src/serve.py .
EXPOSE 8080
ENTRYPOINT ["python", "serve.py"]
CMD ["serve"]
