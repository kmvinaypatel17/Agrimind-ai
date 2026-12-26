FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python -m src.models.train_model
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
