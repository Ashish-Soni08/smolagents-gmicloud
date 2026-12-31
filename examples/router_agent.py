"""Example: Running a smolagents CodeAgent backed by GMI Router (/autoroute)."""

from __future__ import annotations

from smolagents import CodeAgent

from smolagents_gmicloud import GMIRouterModel, GMIRoutingMetadata


def on_route(meta: GMIRoutingMetadata) -> None:
    print(
        f"[GMI Router] selected_model={meta.selected_model} "
        f"mode={meta.selected_mode} task_type={meta.task_type} "
        f"recommendation_id={meta.recommendation_id}"
    )


def main() -> None:
    model = GMIRouterModel(mode="balanced", on_routing_metadata=on_route)
    try:
        agent = CodeAgent(tools=[], model=model, max_steps=4)
        result = agent.run("Calculate 15 factorial using Python.")
        print(result)
    finally:
        model.close()


if __name__ == "__main__":
    main()
