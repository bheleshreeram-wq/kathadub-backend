FROM python:3.11-slim

# Install FFmpeg, aria2 (turbo downloads), and Devanagari fonts for crisp Nepali subtitle burn-in
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    aria2 \
    fonts-noto-core \
    fontconfig \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && fc-cache -fv

# Create non-root user required by Hugging Face Spaces (UID 1000)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PORT=7860

WORKDIR /home/user/app

COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user . .

# Create writable temp directories for TTS cache and FFmpeg MP4 renders
RUN mkdir -p /tmp/kathadub_fastapi_exports

EXPOSE 7860

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
