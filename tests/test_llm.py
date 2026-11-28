import asyncio
import json

import httpx
import pytest

from group_chat_sim.core import TurnError
from group_chat_sim.llm import ChatCompletionGenerator, GenerationRequest


PROMPT = GenerationRequest("system prompt", "user prompt")
ENDPOINT = "https://provider.example/v1/chat/completions"


def completion(content="本地模拟", **choice_fields):
    choice = {"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
    choice.update(choice_fields)
    return httpx.Response(200, json={"choices": [choice]})


@pytest.mark.parametrize("api_key", [None, "fixture-key"])
async def test_posts_exact_endpoint_and_sends_only_configured_authorization(api_key):
    def fixture(request):
        assert request.url == ENDPOINT
        assert request.method == "POST"
        assert request.headers.get("Authorization") == (f"Bearer {api_key}" if api_key else None)
        assert json.loads(request.content) == {"model": "fixture-model", "messages": [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "user prompt"},
        ], "stream": False}
        return completion()

    async with httpx.AsyncClient(transport=httpx.MockTransport(fixture)) as client:
        generator = ChatCompletionGenerator(endpoint=ENDPOINT, model="fixture-model", api_key=api_key, client=client)
        assert (await generator.generate(PROMPT)).text == "本地模拟"


@pytest.mark.parametrize("failure", [429, 503, "network", "timeout"])
async def test_retries_transient_errors_only_until_configured_limit(failure):
    requests = 0

    def fixture(request):
        nonlocal requests
        requests += 1
        if requests == 1:
            if failure == "network":
                raise httpx.ConnectError("hidden transport detail", request=request)
            if failure == "timeout":
                raise httpx.ReadTimeout("hidden timeout detail", request=request)
            return httpx.Response(failure)
        return completion()

    async with httpx.AsyncClient(transport=httpx.MockTransport(fixture)) as client:
        generator = ChatCompletionGenerator(endpoint=ENDPOINT, model="fixture-model", api_key="fixture-key",
                                            client=client, max_attempts=2)
        assert (await generator.generate(PROMPT)).text == "本地模拟"
    assert requests == 2


@pytest.mark.parametrize("status,attempts,calls", [(404, 3, 1), (401, 3, 1), (503, 2, 2), (307, 3, 1)])
async def test_terminal_errors_are_sanitized_and_redirects_are_not_followed(status, attempts, calls):
    seen = []

    def fixture(request):
        seen.append(request.url)
        return httpx.Response(status, text="response with fixture-key",
                              headers={"Location": "https://redirect.example/leak"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(fixture), follow_redirects=True) as client:
        generator = ChatCompletionGenerator(endpoint=ENDPOINT, model="fixture-model", api_key="fixture-key",
                                            client=client, max_attempts=attempts)
        with pytest.raises(TurnError) as result:
            await generator.generate(PROMPT)
    assert result.value.code == f"LLM_HTTP_{status}"
    assert seen == [ENDPOINT] * calls
    assert "fixture-key" not in str(result.value)
    assert "redirect.example" not in str(result.value)


@pytest.mark.parametrize("response,code", [
    (lambda: httpx.Response(200, text="not json"), "LLM_RESPONSE_SCHEMA_INVALID"),
    (lambda: httpx.Response(200, json={"choices": []}), "LLM_RESPONSE_SCHEMA_INVALID"),
    (lambda: completion(finish_reason="length"), "LLM_RESPONSE_TRUNCATED"),
    (lambda: completion(finish_reason="content_filter"), "LLM_RESPONSE_REFUSED"),
    (lambda: completion(message={"role": "assistant", "tool_calls": [{"id": "a"}]}), "LLM_RESPONSE_NOT_TEXT"),
    (lambda: httpx.Response(200, content=b"a" * 1_048_577), "LLM_RESPONSE_TOO_LARGE"),
])
async def test_rejects_invalid_complete_response(response, code):
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: response())) as client:
        generator = ChatCompletionGenerator(endpoint=ENDPOINT, model="fixture-model", api_key="fixture-key",
                                            client=client)
        with pytest.raises(TurnError) as result:
            await generator.generate(PROMPT)
    assert result.value.code == code


async def test_timeout_bounds_the_entire_attempt():
    async def stalled(_request):
        await asyncio.sleep(10)
        pytest.fail("The attempt should have been canceled")

    async with httpx.AsyncClient(transport=httpx.MockTransport(stalled)) as client:
        generator = ChatCompletionGenerator(endpoint=ENDPOINT, model="fixture-model", api_key="fixture-key",
                                            client=client, timeout=1, max_attempts=1)
        with pytest.raises(TurnError) as result:
            await asyncio.wait_for(generator.generate(PROMPT), timeout=3)
    assert result.value.code == "LLM_TIMEOUT"
