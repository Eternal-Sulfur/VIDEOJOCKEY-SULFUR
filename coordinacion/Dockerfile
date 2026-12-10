# SULFUR coordination server. Build from the repo root:
#   docker build -t sulfur-coord coordinacion
#   docker run -d -p 8765:8765 -v sulfur-coord:/data -e SULFUR_TOKENS="andres:...,fabian:..." sulfur-coord
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY servidor.py .
ENV SULFUR_DB=/data/coordinacion.db PORT=8765 HOST=0.0.0.0
VOLUME /data
EXPOSE 8765
CMD ["python", "servidor.py"]
