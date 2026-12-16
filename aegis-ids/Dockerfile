FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --create-home aegis && mkdir -p /app/data /app/models && chown -R aegis /app
USER aegis
EXPOSE 8501
# Train a model on first start if none exists, then serve the dashboard.
CMD ["sh", "-c", "[ -f models/active.json ] || python -m scripts.train; streamlit run ui/app.py --server.port=${PORT:-8501} --server.address=0.0.0.0"]
