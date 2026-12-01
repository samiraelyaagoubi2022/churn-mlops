FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi uvicorn scikit-learn pandas joblib pydantic dill
COPY model/model.joblib /app/model/model.joblib
COPY src/app.py /app/src/app.py
EXPOSE 8000
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]
