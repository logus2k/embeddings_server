# The second reranker on vLLM (server.py): the versions NVIDIA's model card documents for it, measured with Cortex's
# questions on 2026-12-31 (cortex register #963)
FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
# gcc: torch.compile builds a small library when the model starts
RUN apt-get update && apt-get install -y --no-install-recommends gcc g++ libc6-dev && rm -rf /var/lib/apt/lists/*
COPY constraints.txt /tmp/constraints.txt
RUN pip install --no-cache-dir -c /tmp/constraints.txt vllm==0.32.0 torch==2.13.0 transformers==5.19.0 fastapi uvicorn
WORKDIR /app
COPY server.py /app/server.py
EXPOSE 8600
CMD ["uvicorn","server:app","--host","0.0.0.0","--port","8600","--log-level","warning"]
