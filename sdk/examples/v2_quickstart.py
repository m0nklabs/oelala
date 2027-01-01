"""Oelala V2 quickstart example.

Shows the real V2 generation surface: estimate -> generate -> adapters, using a
Supabase JWT bearer token.

Environment variables:
    OELALA_ACCESS_TOKEN  Supabase JWT for V2 (sent as ``Authorization: Bearer``)
    OELALA_BASE_URL      Optional API base URL (defaults to the SDK default)

Notes:
    ``POST /v2/generate`` requires the bearer token; ``POST /v2/estimate`` and
    ``GET /v2/adapters`` are public today (the SDK still sends the configured
    token along, which is harmless). ``oelala_`` API keys do not authenticate
    V2; they currently cover only ``GET /api/v1/credits`` and
    ``GET /api/v1/health``. There is no ``/v2/jobs`` resource: ``v2_generate``
    returns a dispatch ack (``prompt_id``, ``status``, ``compute_target``,
    ``credits_used``) rather than a pollable job handle.
"""

import os

from oelala import OelalaClient, V2GenerationRequest


def main() -> None:
    access_token = os.environ.get("OELALA_ACCESS_TOKEN")
    if not access_token:
        raise SystemExit("Set OELALA_ACCESS_TOKEN to a Supabase JWT bearer token")

    base_url = os.environ.get("OELALA_BASE_URL")
    client = OelalaClient(
        access_token=access_token,
        **({"base_url": base_url} if base_url else {}),
    )

    request = V2GenerationRequest(
        operation="generate",
        target_type="image",
        prompt="a cat riding a unicorn through space",
        width=1024,
        height=1024,
    )

    with client:
        estimate = client.v2_estimate(request)
        print(f"adapter={estimate.adapter} credits_required={estimate.credits_required}")

        result = client.v2_generate(request)
        print(
            f"prompt_id={result.prompt_id} status={result.status} "
            f"compute_target={result.compute_target} credits_used={result.credits_used}"
        )

        adapters = client.v2_adapters()
        print(f"{adapters.count} adapters registered")
        for adapter in adapters.adapters:
            print(f"  {adapter.name}: {', '.join(adapter.supported_ops)}")


if __name__ == "__main__":
    main()
