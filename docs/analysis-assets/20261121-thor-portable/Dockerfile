FROM thor-qwen:r8b-20261121
COPY portable/ /opt/thor/portable/
COPY licenses/ /opt/thor/licenses/
ENV PYTHONPATH=/opt/thor HF_HOME=/data/hf HF_HUB_DISABLE_XET=1 HF_HUB_OFFLINE=0
ENTRYPOINT ["python3", "-m", "portable.portable_entry"]
CMD []
EXPOSE 8000
STOPSIGNAL SIGTERM
