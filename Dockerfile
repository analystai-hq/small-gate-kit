FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir fastapi uvicorn[standard] pydantic transformers sentencepiece numpy httpx

COPY pyproject.toml ./
COPY small_gate_kit ./small_gate_kit
RUN pip install --no-cache-dir --no-deps .

USER 1000:1000
EXPOSE 8000
CMD ["uvicorn", "small_gate_kit.serve:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
