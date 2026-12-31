"""Example: Running a smolagents ToolCallingAgent backed by GMI Cloud Inference Engine."""

from __future__ import annotations

from smolagents import ToolCallingAgent, tool

from smolagents_gmicloud import MODEL_DEEPSEEK_V4_FLASH, GMICloudModel


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers and return the product.

    Args:
        a: The first integer factor.
        b: The second integer factor.
    """
    return a * b


def main() -> None:
    model = GMICloudModel(model_id=MODEL_DEEPSEEK_V4_FLASH, max_tokens=512)
    try:
        agent = ToolCallingAgent(tools=[multiply], model=model, max_steps=4)
        result = agent.run("Use the multiply tool to calculate 47 * 89.")
        print(result)
    finally:
        model.close()


if __name__ == "__main__":
    main()
