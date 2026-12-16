FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md LICENSE NOTICE COMMERCIAL.md ./
COPY core_btr/ ./core_btr/
COPY server.py csv_shootout.py verify_core.py artiq_h5_to_csv.py make_mock_artiq.py docker-entrypoint.sh ./

RUN chmod +x /app/docker-entrypoint.sh \
    && pip install --no-cache-dir . \
    && useradd --uid 10001 --create-home --shell /bin/sh tabsense \
    && chown -R tabsense:tabsense /app

USER 10001:10001
EXPOSE 8000

ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
