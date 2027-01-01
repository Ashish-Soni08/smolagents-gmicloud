"""Guarded live smoke verification script for smolagents-gmicloud.

Makes billed API requests ONLY when passed the exact `--confirm-live` flag.
Argument abbreviation is disabled so flags like `--c` cannot trigger live calls.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from smolagents_gmicloud import (
    DEFAULT_MODEL_ID,
    GMICloudModel,
    GMIRouterModel,
    RoutingMode,
)

DEFAULT_MAX_CALLS = 4
DEFAULT_MAX_TOKENS = 64
DEFAULT_ROUTER_MODES: tuple[RoutingMode, ...] = ("cost", "balanced")


class BudgetTripwire:
    """Local call counter preventing accidental runaway spend during live checks."""

    def __init__(self, max_calls: int) -> None:
        if max_calls < 1:
            raise ValueError("max_calls must be at least 1.")
        self.max_calls = max_calls
        self.calls_made = 0

    def consume(self, label: str) -> None:
        if self.calls_made >= self.max_calls:
            raise RuntimeError(
                f"Budget tripwire tripped before {label!r}: "
                f"limit of {self.max_calls} live calls reached."
            )
        self.calls_made += 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verify_live.py",
        description=(
            "Run guarded live smoke checks against GMI Cloud Inference Engine and GMI Router. "
            "Requires exact --confirm-live."
        ),
        allow_abbrev=False,
    )
    parser.add_argument(
        "--confirm-live",
        action="store_true",
        help="Required exact flag acknowledging live billed API calls.",
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help=f"Model ID for Inference Engine check (default: {DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--max-calls",
        type=int,
        default=DEFAULT_MAX_CALLS,
        help=f"Hard upper bound on total live API calls (default: {DEFAULT_MAX_CALLS}).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Maximum tokens per completion call (default: {DEFAULT_MAX_TOKENS}).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-request HTTP timeout in seconds (default: 120.0).",
    )
    return parser


def run_live_checks(
    *,
    model: GMICloudModel,
    router_factory: type[GMIRouterModel] = GMIRouterModel,
    max_calls: int = DEFAULT_MAX_CALLS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout: float = 120.0,
    router_modes: Sequence[RoutingMode] = DEFAULT_ROUTER_MODES,
) -> list[str]:
    """Execute live verification checks and return summary lines, raising on failure."""
    required_calls = 2 + len(router_modes)
    if max_calls < required_calls:
        raise RuntimeError(
            f"Budget tripwire: --max-calls ({max_calls}) is smaller than the "
            f"{required_calls} live calls required for verification."
        )

    budget = BudgetTripwire(max_calls=max_calls)
    summaries: list[str] = []

    # 1. Model catalog discovery
    budget.consume("GET /models")
    models = model.list_models(timeout=timeout)
    if not models:
        raise RuntimeError("GET /models returned an empty model list.")
    first_model_id = models[0].id.strip()
    if not first_model_id:
        raise RuntimeError("GET /models returned a model with an empty ID.")
    summaries.append(f"[PASS] list_models(): {len(models)} models (first: {first_model_id})")

    # 2. Direct Inference Engine completion
    budget.consume("GMICloudModel.generate")
    reply = model.generate(
        [{"role": "user", "content": "Reply with exactly the word PONG."}],
        max_tokens=max_tokens,
    )
    if not isinstance(reply.content, str) or not reply.content.strip():
        raise RuntimeError("GMICloudModel.generate() returned empty content.")
    if not model.model_id or not model.model_id.strip():
        raise RuntimeError("GMICloudModel is missing a valid model_id.")
    summaries.append(
        f"[PASS] GMICloudModel.generate({model.model_id}): {reply.content.strip()[:60]!r}"
    )

    # 3. GMI Router checks across requested modes
    for mode in router_modes:
        budget.consume(f"GMIRouterModel(mode={mode}).generate")
        with router_factory(mode=mode, timeout=timeout) as router:
            router_reply = router.generate(
                [{"role": "user", "content": "Reply with one short sentence confirming OK."}]
            )
            if not isinstance(router_reply.content, str) or not router_reply.content.strip():
                raise RuntimeError(f"GMIRouterModel(mode={mode!r}) returned empty content.")

            meta = router.last_routing_metadata
            if meta is None or not meta.selected_model or not meta.selected_model.strip():
                raise RuntimeError(
                    f"GMIRouterModel(mode={mode!r}) did not return a selected_model."
                )
            if meta.selected_mode is not None and meta.selected_mode != mode:
                raise RuntimeError(
                    f"GMIRouterModel(mode={mode!r}) mode mismatch: "
                    f"expected selected_mode={mode!r}, got {meta.selected_mode!r}."
                )
            summaries.append(
                f"[PASS] GMIRouterModel(mode={mode}): selected_model={meta.selected_model}, "
                f"recommendation_id={meta.recommendation_id}"
            )

    return summaries


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    if not args.confirm_live:
        print(
            "Refusing to run live billed checks without exact --confirm-live flag.",
            file=sys.stderr,
        )
        return 2

    if args.max_calls < 1:
        print("--max-calls must be at least 1.", file=sys.stderr)
        return 2

    try:
        with GMICloudModel(
            model_id=args.model_id,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
        ) as model:
            lines = run_live_checks(
                model=model,
                max_calls=args.max_calls,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
    except Exception as exc:
        print(f"[FAIL] Live verification failed: {exc}", file=sys.stderr)
        return 1

    for line in lines:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
