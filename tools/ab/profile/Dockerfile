# The served image plus an nsys launch wrapper; built by capture.sh as tensorfold-inkling2-small:nsys-<patches hash>.
ARG BASE
FROM ${BASE}
COPY nsys-wrap.sh /nsys-wrap.sh
RUN chmod +x /nsys-wrap.sh
ENTRYPOINT ["/opt/nvidia/nvidia_entrypoint.sh", "/nsys-wrap.sh"]
