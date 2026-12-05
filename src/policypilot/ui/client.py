"""HTTP client for the PolicyPilot API, turning every failure into a readable message."""

import httpx

UNAVAILABLE = (
    "The PolicyPilot service is unavailable right now. Check that the API is running and try again."
)
NOT_READY = (
    "The PolicyPilot service isn't ready: the policy indexes need to be built (`make ingest`)."
)
PROVIDER = "The language model provider didn't respond. Please try again in a moment."


class ApiError(Exception):
    """An error with a message that is safe to show to users."""


def ask(api_url: str, question: str, timeout: float = 90.0) -> dict:
    try:
        response = httpx.post(
            f"{api_url.rstrip('/')}/ask", json={"question": question}, timeout=timeout
        )
    except httpx.HTTPError as exc:
        raise ApiError(UNAVAILABLE) from exc
    if response.status_code == 200:
        return response.json()
    if response.status_code == 422:
        raise ApiError("Please enter a non-empty question that is not too long.")
    if response.status_code == 503:
        raise ApiError(NOT_READY)
    if response.status_code == 502:
        raise ApiError(PROVIDER)
    raise ApiError(UNAVAILABLE)
