"""Example: Running a smolagents CodeAgent backed by GMI Cloud Inference Engine."""

from __future__ import annotations

from smolagents import CodeAgent

from smolagents_gmicloud import MODEL_DEEPSEEK_V4_FLASH, GMICloudModel


def main() -> None:
    model = GMICloudModel(model_id=MODEL_DEEPSEEK_V4_FLASH, max_tokens=1024)
    try:
        agent = CodeAgent(tools=[], model=model, max_steps=4)
        result = agent.run("Compute the sum of the first 20 prime numbers.")
        print(result)
    finally:
        model.close()


if __name__ == "__main__":
    main()
