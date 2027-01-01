# smolagents-gmicloud

Standalone model provider connecting [Hugging Face `smolagents`](https://github.com/huggingface/smolagents) to the [GMI Cloud Inference Engine](https://docs.gmicloud.ai/inference-engine/api-reference/llm-api-reference) and [GMI Router (`/autoroute`)](https://docs.gmicloud.ai/inference-engine/gmi-router/gmi-router-overview).

## Features

- **`GMICloudModel`**: Native `smolagents.OpenAIModel` subclass pre-configured for `https://api.gmi-serving.com/v1` with `GMI_API_KEY` and optional `X-Organization-ID` (`GMI_ORG_ID`). Works with `CodeAgent`, `ToolCallingAgent`, tool calling, streaming (`generate_stream()`), and direct `generate()` calls.
- **Model Discovery**: `GMICloudModel.list_models()` queries `GET /models` and returns typed `GMIModelInfo` entries with strict JSON validation.
- **`GMIRouterModel`**: Native `smolagents.Model` subclass calling text-only GMI Router (`POST https://console.gmicloud.ai/api/v1/ie/recommendation/autoroute`) across `cost`, `balanced`, and `quality` routing modes with both non-streaming JSON and SSE streaming support (use with `CodeAgent` or direct calls; use `GMICloudModel` for native tool calling or `ToolCallingAgent`).
- **Routing Observability**: Captures typed `GMIRoutingMetadata` (`selected_model`, `task_type`, `selected_mode`, `fallback_models`, `recommendation_id`, including `X-Recommendation-ID` header fallback) on `last_routing_metadata` and optional `on_routing_metadata` callbacks.
- **Hardened Configuration & Error Handling**: Strict header and URL validation, `follow_redirects=False` on HTTP calls, 64 KiB cap on error body reads, typed `GMICloudError` exceptions, and automatic credential redaction across `repr()`, `to_dict()`, error messages, and tracebacks.

## Installation

Install directly from GitHub:

```bash
pip install git+https://github.com/Ashish-Soni08/smolagents-gmicloud.git
```

Once `0.1.0` is published on PyPI, you will also be able to install it with:

```bash
pip install smolagents-gmicloud
```

Requires Python 3.11 or newer.

## Configuration

Set your GMI Cloud API key in the environment (or pass `api_key=...` explicitly):

```bash
export GMI_API_KEY="your-gmi-api-key"
# Optional:
export GMI_ORG_ID="your-org-id"
export GMI_BASE_URL="https://api.gmi-serving.com/v1"
export GMI_ROUTER_BASE_URL="https://console.gmicloud.ai/api/v1/ie/recommendation"
```

Curated model constants exported from `smolagents_gmicloud`:

- `MODEL_DEEPSEEK_V4_FLASH` (`deepseek-ai/DeepSeek-V4-Flash-0731`, default)
- `MODEL_DEEPSEEK_V4_PRO` (`deepseek-ai/DeepSeek-V4-Pro`)
- `MODEL_KIMI_K3` (`moonshotai/kimi-k3`)
- `MODEL_GLM_5_3_FLASH` (`zai-org/GLM-5.3-Flash`)
- `MODEL_QWEN_3_8_MAX` (`Qwen/Qwen3.8-Max`)

## Quickstart

### `CodeAgent` with `GMICloudModel`

```python
from smolagents import CodeAgent
from smolagents_gmicloud import GMICloudModel, MODEL_DEEPSEEK_V4_FLASH

with GMICloudModel(model_id=MODEL_DEEPSEEK_V4_FLASH) as model:
    agent = CodeAgent(tools=[], model=model)
    result = agent.run("Compute the sum of squares from 1 to 10.")
    print(result)
```

### `ToolCallingAgent` with `GMICloudModel`

```python
from smolagents import ToolCallingAgent, tool
from smolagents_gmicloud import GMICloudModel, MODEL_DEEPSEEK_V4_FLASH


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers.

    Args:
        a: First integer.
        b: Second integer.
    """
    return a * b


with GMICloudModel(model_id=MODEL_DEEPSEEK_V4_FLASH) as model:
    agent = ToolCallingAgent(tools=[multiply], model=model)
    print(agent.run("What is 37 multiplied by 43?"))
```

### Streaming Responses

Both `GMICloudModel` and `GMIRouterModel` implement `generate_stream()` yielding `ChatMessageStreamDelta`:

```python
from smolagents_gmicloud import GMICloudModel

with GMICloudModel() as model:
    for delta in model.generate_stream([{"role": "user", "content": "Write a haiku about GPUs."}]):
        if delta.content:
            print(delta.content, end="", flush=True)
    print()
```

### Model Discovery

```python
from smolagents_gmicloud import GMICloudModel

with GMICloudModel() as model:
    for info in model.list_models():
        print(info.id)
```

## GMI Router (`/autoroute`)

`GMIRouterModel` targets text-only `/autoroute` requests and routes each request automatically using one of three modes:

- `"cost"`: favors lower-cost models suited to the prompt
- `"balanced"`: balances latency, cost, and quality (default)
- `"quality"`: favors higher-capability models for harder tasks

Use `GMIRouterModel` with `CodeAgent` or direct `generate()` / `generate_stream()` calls. Native tool calling (`tools_to_call_from` / `ToolCallingAgent`), `response_format`, non-text content blocks (such as images), and OpenAI generation kwargs (such as `temperature` or `max_tokens`) are not supported by `/autoroute` and raise `GMIConfigError` — use `GMICloudModel` for those workflows. Per-call `mode` and `timeout` overrides are supported.

```python
from smolagents import CodeAgent
from smolagents_gmicloud import GMIRouterModel, GMIRoutingMetadata


def log_route(meta: GMIRoutingMetadata) -> None:
    print(
        f"Routed to {meta.selected_model} "
        f"(mode={meta.selected_mode}, task={meta.task_type}, id={meta.recommendation_id})"
    )


with GMIRouterModel(mode="balanced", on_routing_metadata=log_route) as model:
    agent = CodeAgent(tools=[], model=model)
    answer = agent.run("Calculate the 12th Fibonacci number.")
    print(answer)
    print("Last routing decision:", model.last_routing_metadata)
```

### Timeouts

Both `GMICloudModel` and `GMIRouterModel` default to `timeout=120.0` seconds on the client. For non-streaming `/autoroute` calls, GMI Router's server-side window can reach 10 minutes. Pass a higher client timeout (for example `GMIRouterModel(mode="quality", timeout=600.0)`) if you run long non-streaming tasks.

## Error Handling

All package errors inherit from `GMICloudError`:

| Exception | Cause |
|---|---|
| `GMIConfigError` | Missing or invalid API key, header value, URL, timeout, or routing mode |
| `GMIAuthError` | HTTP 401 or 403 authentication/authorization failure |
| `GMIRateLimitError` | HTTP 429 rate limit exceeded (includes parsed `retry_after` when present) |
| `GMIAPIError` | Other HTTP 4xx/5xx API errors (carries `status_code`, `request_id`, capped `response_body`) |
| `GMITransportError` | Connection, DNS, TLS, or timeout failures |
| `GMIInvalidResponseError` | Malformed JSON, invalid UTF-8, empty 200 payload, missing fields, or unexpected redirect |
| `GMIStreamError` | Mid-stream SSE error frame, invalid JSON frame, or broken stream transport |

```python
from smolagents_gmicloud import GMIAuthError, GMICloudError, GMICloudModel

try:
    with GMICloudModel() as model:
        reply = model.generate([{"role": "user", "content": "Hello"}])
        print(reply.content)
except GMIAuthError as exc:
    print(f"Check GMI_API_KEY (HTTP {exc.status_code}): {exc.message}")
except GMICloudError as exc:
    print(f"GMI Cloud request failed: {exc}")
```

## Live Verification

An explicit opt-in verification script is included at `scripts/verify_live.py`. It refuses to make network calls unless you pass the exact `--confirm-live` flag (abbreviations such as `--c` are rejected) and enforces a local call budget cap (`--max-calls`, default `4`):

```bash
export GMI_API_KEY="your-gmi-api-key"
python scripts/verify_live.py --confirm-live
```

## Development

```bash
pip install -e ".[dev]"
ruff check .
ruff format --check .
pyright
mypy src tests scripts examples
pytest -v
python -m build
twine check --strict dist/*
```

## Releasing

Releases are automated via `.github/workflows/release.yml` using PyPI Trusted Publishing (OIDC):

1. Update `version` in `pyproject.toml`, `__version__` in `src/smolagents_gmicloud/__init__.py`, and `CHANGELOG.md`.
2. Merge to `main` and confirm CI is green.
3. Push an annotated tag matching the package version (for example `git tag -a v0.1.0 -m "Release v0.1.0" && git push origin v0.1.0`).

You can also trigger the workflow manually via GitHub Actions with `dry_run: true` to build and run `twine check --strict` without publishing.

## License

MIT License. See `LICENSE`.
