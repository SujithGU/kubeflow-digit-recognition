FROM python:3.11-slim
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY src ./src
COPY conf ./conf
RUN pip install --no-cache-dir "torch>=2.7" "torchvision>=0.22" --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir .
ENTRYPOINT ["python", "-m"]