"""Example: Listing available models from the GMI Cloud Inference Engine."""

from __future__ import annotations

from smolagents_gmicloud import GMICloudModel


def main() -> None:
    with GMICloudModel() as model:
        models = model.list_models()
        print(f"Found {len(models)} models on GMI Cloud:")
        for info in models:
            owner = f" ({info.owned_by})" if info.owned_by else ""
            print(f"  - {info.id}{owner}")


if __name__ == "__main__":
    main()
