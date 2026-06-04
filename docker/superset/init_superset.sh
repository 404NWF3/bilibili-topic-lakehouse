#!/usr/bin/env bash
set -euo pipefail

export SUPERSET_CONFIG_PATH=/app/pythonpath/superset_config.py

python - <<'PY'
import os
import sys
import time
import urllib.request

trino_url = os.environ.get("SUPERSET_TRINO_HEALTH_URL", "http://trino:8080/v1/info")
deadline = time.time() + 180

while time.time() < deadline:
    try:
        with urllib.request.urlopen(trino_url, timeout=5) as response:
            if response.status < 500:
                print(f"trino_ready={trino_url}")
                sys.exit(0)
    except Exception as exc:
        print(f"waiting_for_trino={exc}")
    time.sleep(5)

raise SystemExit(f"Trino did not become ready before timeout: {trino_url}")
PY

superset db upgrade

superset fab create-admin \
  --username "${SUPERSET_ADMIN_USERNAME:-admin}" \
  --firstname Admin \
  --lastname User \
  --email "${SUPERSET_ADMIN_EMAIL:-admin@example.com}" \
  --password "${SUPERSET_ADMIN_PASSWORD:-admin}" || true

superset init

python /app/docker/bootstrap_gold_assets.py || {
  echo "WARNING: Superset Gold asset bootstrap failed. Superset will still start; follow docs/SUPERSET_GOLD_DASHBOARD.md to create assets manually."
}

exec superset run -h 0.0.0.0 -p 8088 --with-threads
