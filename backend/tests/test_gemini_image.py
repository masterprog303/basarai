import base64
from types import SimpleNamespace

import pytest

from app.services.providers import gemini_image
from app.services.providers.base import ProviderError


def test_gemini_generate_uses_v1beta_and_returns_bytes(monkeypatch):
    captured = {}

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return SimpleNamespace(
                response_id="resp_123",
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(
                            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=b"png-bytes"))]
                        )
                    )
                ],
            )

    class FakeClient:
        def __init__(self, *, api_key, http_options):
            captured["api_key"] = api_key
            captured["http_options"] = http_options
            self.models = FakeModels()

    monkeypatch.setattr(gemini_image.genai, "Client", FakeClient)

    result = gemini_image.gemini_generate(
        api_key="test-key",
        prompt="A banner",
        aspect_ratio="1:1",
        model="gemini-3-pro-image-preview",
    )

    assert captured["http_options"].api_version == "v1beta"
    assert captured["http_options"].timeout == 120000
    assert captured["model"] == "gemini-3-pro-image-preview"
    assert result.image_bytes == b"png-bytes"
    assert result.request_id == "resp_123"


def test_gemini_generate_decodes_base64_string(monkeypatch):
    encoded = base64.b64encode(b"decoded-bytes").decode("ascii")

    class FakeModels:
        def generate_content(self, **_kwargs):
            return SimpleNamespace(
                response_id=None,
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(
                            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=encoded))]
                        )
                    )
                ],
            )

    class FakeClient:
        def __init__(self, **_kwargs):
            self.models = FakeModels()

    monkeypatch.setattr(gemini_image.genai, "Client", FakeClient)

    result = gemini_image.gemini_generate(
        api_key="test-key",
        prompt="A banner",
        aspect_ratio="16:9",
        model="gemini-3-pro-image-preview",
    )
    assert result.image_bytes == b"decoded-bytes"


def test_gemini_generate_raises_empty_response_when_no_image(monkeypatch):
    class FakeModels:
        def generate_content(self, **_kwargs):
            return SimpleNamespace(candidates=[])

    class FakeClient:
        def __init__(self, **_kwargs):
            self.models = FakeModels()

    monkeypatch.setattr(gemini_image.genai, "Client", FakeClient)

    with pytest.raises(ProviderError) as exc_info:
        gemini_image.gemini_generate(
            api_key="test-key",
            prompt="A banner",
            aspect_ratio="1:1",
            model="gemini-3-pro-image-preview",
        )
    assert exc_info.value.code == "EMPTY_RESPONSE"
