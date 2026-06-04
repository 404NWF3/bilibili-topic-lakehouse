from __future__ import annotations

import json
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener

from .config import HttpConfig
from .utils import parse_cookie_header


class HttpClient:
    def __init__(self, config: HttpConfig):
        self.config = config
        proxy = {"http": config.proxy, "https": config.proxy} if config.proxy else {}
        self.opener = build_opener(ProxyHandler(proxy))
        self.cookie_header = parse_cookie_header(config.cookie_file)

    def get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        payload = self.get_bytes(url, params=params, headers=headers)
        return json.loads(payload.decode("utf-8"))

    def get_bytes(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> bytes:
        final_url = url
        if params:
            final_url += ("&" if "?" in url else "?") + urlencode(params)
        request_headers = {
            "User-Agent": self.config.user_agent,
            "Accept": "*/*",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            "Connection": "keep-alive",
        }
        if self.cookie_header:
            request_headers["Cookie"] = self.cookie_header
        request_headers.update(headers or {})

        last_error: Exception | None = None
        attempts = max(1, self.config.retries + 1)
        for attempt in range(attempts):
            try:
                request = Request(final_url, headers=request_headers, method="GET")
                with self.opener.open(request, timeout=self.config.timeout_seconds) as response:
                    return response.read()
            except HTTPError as exc:
                last_error = exc
                if exc.code not in {412, 429, 500, 502, 503, 504}:
                    raise
            except URLError as exc:
                last_error = exc

            if attempt < attempts - 1:
                time.sleep(self.config.backoff_seconds * (2**attempt))

        raise RuntimeError(f"GET failed after {attempts} attempts: {final_url}: {last_error}")

