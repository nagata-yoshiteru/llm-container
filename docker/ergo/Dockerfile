# The stable server-cuda image predates Ergo. Reuse its CUDA 12.8 runtime.
FROM ghcr.io/ggml-org/llama.cpp:server-cuda@sha256:748b8561f64c23e7314af553d51d072831822e4856c75abac3647e5988fdb366
ADD --checksum=sha256:7daafb3c353abf1405e33dbe4ab47a6d076bbea456ebfebece91d7b11c9e5a7e https://github.com/ggml-org/llama.cpp/releases/download/b12939/llama-b12939-bin-ubuntu-cuda-12.8-x64.tar.gz /tmp/ergo-server.tar.gz
RUN mkdir -p /opt/ergo && tar xzf /tmp/ergo-server.tar.gz -C /opt/ergo --strip-components=1 && rm /tmp/ergo-server.tar.gz
WORKDIR /opt/ergo
ENV LD_LIBRARY_PATH=/opt/ergo:${LD_LIBRARY_PATH}
ENTRYPOINT ["/opt/ergo/llama-server"]
