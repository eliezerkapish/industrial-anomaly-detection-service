FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install Python dependencies first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy API source code and exported ONNX model
COPY api ./api
# Update this path if you store the model under models/pressure_anomaly.onnx
COPY pressure_anomaly.onnx ./pressure_anomaly.onnx

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
