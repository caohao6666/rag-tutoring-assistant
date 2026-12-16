"""OpenAI 兼容客户端构造。

本机模型服务（如 Ollama）不应经过系统代理，否则在开启 Clash 等代理后
访问 127.0.0.1 会被转发并返回 502。这里统一对回环地址关闭环境代理。
"""

from __future__ import annotations

from urllib.parse import urlparse

from openai import OpenAI

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def create_openai_client(
    *,
    api_key: str,
    base_url: str,
    timeout: float = 180.0,
) -> OpenAI:
    """创建 OpenAI 兼容客户端；回环地址绕过系统代理。"""
    host = (urlparse(base_url or "").hostname or "").lower()
    if host in _LOOPBACK_HOSTS:
        import httpx

        return OpenAI(
            api_key=api_key,
            base_url=base_url,
            http_client=httpx.Client(trust_env=False, timeout=timeout),
        )
    return OpenAI(api_key=api_key, base_url=base_url)
