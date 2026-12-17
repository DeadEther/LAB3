FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime
WORKDIR /lab
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["bash", "pipeline.sh", "local"]
