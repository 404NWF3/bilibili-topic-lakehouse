FROM apache/superset:3.1.2

USER root

RUN pip install --no-cache-dir "trino[sqlalchemy]"

COPY superset_config.py /app/pythonpath/superset_config.py
COPY init_superset.sh /app/docker/init_superset.sh
COPY bootstrap_gold_assets.py /app/docker/bootstrap_gold_assets.py

RUN chmod +x /app/docker/init_superset.sh

USER superset
