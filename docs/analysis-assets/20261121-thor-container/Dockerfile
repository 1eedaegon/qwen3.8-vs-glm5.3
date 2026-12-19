FROM vllm/vllm-openai@sha256:d825baf9ce4b1b6bfc5ecc7b79880c7e6748c65a72d697ce3d47607aafa84c6e
COPY overlay/ /usr/local/lib/python3.12/dist-packages/
COPY assets/ /opt/qwen4exp/
COPY entry.py defaults.json overlays.json /opt/thor/
LABEL org.opencontainers.image.title="Thor Qwen validated recipe candidate"
ENTRYPOINT ["python3", "/opt/thor/entry.py"]
CMD []
STOPSIGNAL SIGTERM
