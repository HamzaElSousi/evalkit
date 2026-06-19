import httpx
import pytest

from evalkit.models import ConfigError, TargetConfig
from evalkit.target import (
    HttpTarget,
    build_target,
    extract_path,
    render_body,
)


def test_render_body_escapes_quotes():
    out = render_body('{"q": "{{input}}"}', 'he said "hi"')
    assert out == '{"q": "he said \\"hi\\""}'


def test_extract_path_nested_and_missing():
    data = {"data": {"text": "hello"}}
    assert extract_path(data, "data.text") == "hello"
    assert extract_path(data, "data.missing") is None
    assert extract_path("raw", None) == "raw"


def test_build_target_validates_required_fields():
    with pytest.raises(ConfigError, match="url"):
        build_target(TargetConfig(type="http"))
    with pytest.raises(ConfigError, match="function"):
        build_target(TargetConfig(type="fn"))
    with pytest.raises(ConfigError, match="Unknown target type"):
        build_target(TargetConfig(type="bogus"))


def _http_target(handler, **cfg):
    config = TargetConfig(type="http", url="http://test/api", response_path="answer", **cfg)
    target = HttpTarget(config)
    target._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return target


async def test_http_extracts_response_path():
    def handler(request):
        return httpx.Response(200, json={"answer": "42", "usage": {"total_tokens": 5}})

    target = _http_target(handler, body_template='{"message": "{{input}}"}')
    resp = await target.call("what?")
    assert resp.text == "42"
    assert resp.error is None
    assert resp.usage["total_tokens"] == 5
    await target.aclose()


async def test_http_4xx_is_error_not_crash():
    def handler(request):
        return httpx.Response(500, text="boom")

    target = _http_target(handler)
    resp = await target.call("q")
    assert resp.text is None
    assert "HTTP 500" in resp.error
    await target.aclose()


async def test_http_missing_response_path():
    def handler(request):
        return httpx.Response(200, json={"other": "x"})

    target = _http_target(handler)
    resp = await target.call("q")
    assert resp.text is None
    assert "response_path" in resp.error
    await target.aclose()


async def test_fn_target_via_echo_app():
    target = build_target(TargetConfig(type="fn", function="examples.echo_app:answer"))
    resp = await target.call("How much does it cost?")
    assert "$20" in resp.text
    assert resp.error is None


def test_fn_target_unknown_callable_is_configerror():
    with pytest.raises(ConfigError, match="not a callable"):
        build_target(TargetConfig(type="fn", function="examples.echo_app:does_not_exist"))
