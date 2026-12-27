FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# the versions the image of 2026-12-05 holds, measured with all three models (a rebuild without them took a newer
# transformers, 2026-12-26)
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 \
 && pip install --no-cache-dir transformers==5.24.1 tokenizers==0.23.3 huggingface_hub==2.5.0 safetensors==0.8.0 \
      numpy==2.5.5 fastapi==0.165.0 "uvicorn[standard]==0.55.0" pydantic==2.14.4
WORKDIR /app
COPY app.py /app/app.py
# a second reranker's scores on the first's scale (app.py RERANK2_CALIBRATION)
COPY calibration /app/calibration
EXPOSE 8600
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8600","--log-level","warning"]
