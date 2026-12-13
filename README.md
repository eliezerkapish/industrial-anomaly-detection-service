# From Notebook to Production — Industrial Anomaly Detection Service

End-to-end anomaly detection service for industrial pressure time-series data, designed to take exploratory notebook models into production with experiment traceability, low-latency inference, and automated deployment.

## Architecture and Stack

- **Analytical Storage & Querying:** DuckDB for fast ingestion and SQL-based sensor feature preparation.
- **Experiment Tracking:** MLflow for versioning parameters, metrics, and training artifacts.
- **Optimized Inference:** ONNX / ONNX Runtime for portable, efficient model serving.
- **Production API:** FastAPI exposing prediction and health-check endpoints.
- **Containerization:** Docker for a reproducible runtime environment.
- **CI/CD:** GitHub Actions for automated testing, validation, and delivery workflows.
- **Interactive Demo:** Gradio hosted on a Hugging Face ZeroGPU Space for live web inference.

## Project Structure

```text
industrial-anomaly-detection-service/
├── notebooks/       # Exploratory and prototyping notebooks
├── .gitignore
└── README.md
```

## Data

No proprietary operational or plant data is stored in this repository.
