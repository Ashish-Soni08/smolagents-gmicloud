# Changelog

All notable changes to `smolagents-gmicloud` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-31

### Added
- `GMICloudModel`, a native Hugging Face `smolagents` model connecting `CodeAgent`, `ToolCallingAgent`, and direct generation calls to the GMI Cloud Inference Engine (`https://api.gmi-serving.com/v1`).
- `GMICloudModel.list_models()` for discovering available models via `GET /models` with typed `GMIModelInfo` records and strict JSON validation.
- `GMIRouterModel`, a native `smolagents.Model` subclass targeting GMI Router (`POST https://console.gmicloud.ai/api/v1/ie/recommendation/autoroute`) across `cost`, `balanced`, and `quality` modes with non-streaming and SSE streaming support.
- Typed `GMIRoutingMetadata` tracking via `last_routing_metadata` and optional `on_routing_metadata` callbacks, including `X-Recommendation-ID` header fallback.
- Strict configuration and header validation (`GMICloudConfig`, `validate_header_value`, `validate_base_url`), automatic credential redaction in exceptions and tracebacks, and typed `GMICloudError` exceptions.
- Examples for `CodeAgent`, `ToolCallingAgent`, `GMIRouterModel`, and model listing, plus a guarded `scripts/verify_live.py` verifier.
