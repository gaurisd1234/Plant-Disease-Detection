FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt

# Install CPU PyTorch wheels first so the container stays compact and works without NVIDIA runtime,
# then install the remaining pinned dependencies from requirements.txt.
RUN pip install --upgrade pip \
    && pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu \
    && grep -vE '^(torch|torchvision)==' /app/requirements.txt > /tmp/req-nocuda.txt \
    && pip install -r /tmp/req-nocuda.txt

COPY app.py /app/app.py
COPY configs/ /app/configs/
COPY src/ /app/src/
COPY results/ /app/results/
COPY checkpoints/resnet18_class_balanced_ce_seed42.pt* /app/checkpoints/

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health')" || exit 1

ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
