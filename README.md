# Do Notebook à Produção — Serviço de Detecção de Anomalia Industrial

Serviço end-to-end para detecção de anomalias em séries temporais de pressão industrial, estruturado para levar modelos exploratórios de notebooks para produção com rastreabilidade, baixa latência e deploy automatizado.

## Arquitetura e Stack

- **Armazenamento e Consulta Analítica:** DuckDB para leitura rápida e preparação de dados de sensores.
- **Rastreamento de Experimentos:** MLflow para versionamento de parâmetros, métricas e artefatos de treino.
- **Inferência Otimizada:** ONNX / ONNX Runtime para portabilidade e inferência eficiente do modelo.
- **API de Produção:** FastAPI expondo endpoints de predição e verificação de saúde do serviço.
- **Empacotamento:** Docker para padronização do ambiente de execução.
- **CI/CD:** GitHub Actions para testes automatizados, validação e pipeline de entrega.
- **Demonstração Interativa:** Gradio em Hugging Face ZeroGPU Space para interface web de demonstração.

## Estrutura do Projeto

```text
industrial-anomaly-detection-service/
├── notebooks/       # Notebooks de exploração e prototipagem
├── .gitignore
└── README.md
```

## Dados

Nenhum dado operacional ou de planta industrial é armazenado neste repositório.
