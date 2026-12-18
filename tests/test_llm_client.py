"""OpenAI 兼容客户端的构造测试。"""

from app import llm_client


class _FakeOpenAI:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def test_loopback_base_url_disables_system_proxy(monkeypatch):
    monkeypatch.setattr(llm_client, "OpenAI", _FakeOpenAI)

    client = llm_client.create_openai_client(
        api_key="test-key",
        base_url="http://127.0.0.1:11434/v1",
        timeout=12.5,
        max_retries=1,
    )

    assert "http_client" in client.kwargs
    assert getattr(client.kwargs["http_client"], "_trust_env", None) in (False, None)
    assert client.kwargs["http_client"].timeout.read == 12.5
    assert client.kwargs["max_retries"] == 1


def test_remote_base_url_keeps_default_env_proxy(monkeypatch):
    monkeypatch.setattr(llm_client, "OpenAI", _FakeOpenAI)

    client = llm_client.create_openai_client(
        api_key="test-key",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        timeout=7.5,
        max_retries=0,
    )

    assert "http_client" not in client.kwargs
    assert client.kwargs["timeout"] == 7.5
    assert client.kwargs["max_retries"] == 0
