FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
RUN groupadd --gid 10001 aicraft && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin aicraft
WORKDIR /app
COPY --chown=aicraft:aicraft pyproject.toml README.md ./
COPY --chown=aicraft:aicraft python ./python
COPY --chown=aicraft:aicraft examples ./examples
RUN pip install --no-cache-dir -e .
USER 10001:10001
EXPOSE 8080
ENTRYPOINT ["aicraft-serve"]
