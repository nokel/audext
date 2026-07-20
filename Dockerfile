FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create data directories
RUN mkdir -p /data/input /data/output /data/reference

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV LC_ALL=C.UTF-8
ENV LANG=C.UTF-8

# Expose port for GUI (if running in Docker with display)
EXPOSE 6000

# Default command
ENTRYPOINT ["python", "main.py"]

# Usage examples:
# 
# Build image:
#   docker build -t character-extractor .
#
# Run with CLI:
#   docker run --rm \
#     -v $(pwd)/videos:/data/input \
#     -v $(pwd)/results:/data/output \
#     -v $(pwd)/reference.wav:/data/reference/voice.wav \
#     character-extractor \
#       --video /data/input/video.mp4 \
#       --reference /data/reference/voice.wav \
#       --output /data/output/
#
# Run with GPU support:
#   docker run --rm --gpus all \
#     -v $(pwd)/videos:/data/input \
#     -v $(pwd)/results:/data/output \
#     character-extractor \
#       --video /data/input/video.mp4 \
#       --reference /data/reference/voice.wav \
#       --output /data/output/ \
#       --device cuda
#
# Run GUI (with X11 forwarding on Linux):
#   docker run --rm \
#     -e DISPLAY=$DISPLAY \
#     -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
#     -v $(pwd):/workspace \
#     character-extractor \
#       python gui.py
