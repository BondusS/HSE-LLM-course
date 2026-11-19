FROM vllm/vllm-openai:v0.22.0-cu129@sha256:14f7be59bea024f60a7cb7076ce5666d7c72751354a3db22cb713af28cffa2cf

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/benchmark \
    && /opt/benchmark/bin/pip install --no-cache-dir \
        aiperf==0.13.0 transformers==5.22.1 matplotlib==3.10.1

ENV PATH="/opt/benchmark/bin:${PATH}" \
    HF_HOME=/hf-cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PYTHONUNBUFFERED=1

WORKDIR /homework
COPY benchmark.sh load_test.sh serve.sh serve_sglang.sh ./
COPY run_task1.sh run_task2.sh run_task3.sh run_all.sh ./
COPY lib ./lib
COPY configs ./configs
COPY scripts ./scripts
COPY data ./data
ENTRYPOINT []
CMD ["bash"]
