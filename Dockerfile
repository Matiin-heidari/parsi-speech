# parsi-speech as an OpenAI-compatible speech server.
#   docker build -t parsi-speech .
#   docker run -p 127.0.0.1:8000:8000 -v parsi-models:/models parsi-speech
FROM python:3.13-slim

COPY pyproject.toml README.md LICENSE NOTICE /build/
COPY src /build/src
RUN pip install --no-cache-dir "/build[serve]" && rm -rf /build \
    && useradd --create-home parsi && mkdir /models && chown parsi /models

USER parsi
# Models are downloaded here on first start; keep it in a volume.
ENV PARSI_SPEECH_HOME=/models
VOLUME /models
EXPOSE 8000
HEALTHCHECK --start-period=5m CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=3)"]
ENTRYPOINT ["parsi"]
CMD ["serve", "--host", "0.0.0.0", "--preload"]
