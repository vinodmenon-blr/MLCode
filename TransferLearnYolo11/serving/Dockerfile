FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# ffmpeg is required to encode browser-compatible H.264 output video clips
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY custom_bytetrack.yaml predictor.py violation_analyser.py ./

EXPOSE 8080
CMD ["uvicorn", "predictor:app", "--host", "0.0.0.0", "--port", "8080"]