import httpx
from google.genai import errors as genai_errors

try:
    import httpx2
except ImportError:  # pragma: no cover - google-genai <3 uses httpx directly
    httpx2 = None  # type: ignore[assignment]

ERROR_USER_MESSAGES: dict[str, str] = {
    "INVALID_KEY":           "Your provider key was rejected. Please check your keys.",
    "RATE_LIMITED":          "The provider is currently rate-limiting your account. Please try again in a moment.",
    "CONTENT_POLICY":        "The provider refused this prompt due to its content policy. Please try a different description.",
    "TIMEOUT":               "The request took too long to complete. Please try again.",
    "NETWORK":               "Could not reach the provider. Please check your connection and try again.",
    "EMPTY_RESPONSE":        "The provider returned no image. Please try again.",
    "PROVIDER_CLIENT_ERROR": "The provider rejected this request. Please try again or adjust your prompt.",
    "PROVIDER_SERVER_ERROR": "The provider service is temporarily unavailable. Please try again.",
}

_TIMEOUT_EXCEPTIONS: tuple[type[BaseException], ...] = (
    (httpx.TimeoutException, httpx2.TimeoutException)
    if httpx2 is not None
    else (httpx.TimeoutException,)
)
_NETWORK_EXCEPTIONS: tuple[type[BaseException], ...] = (
    (
        httpx.ConnectError,
        httpx.ReadError,
        httpx.WriteError,
        httpx.RemoteProtocolError,
        httpx2.ConnectError,
        httpx2.ReadError,
        httpx2.WriteError,
        httpx2.RemoteProtocolError,
    )
    if httpx2 is not None
    else (
        httpx.ConnectError,
        httpx.ReadError,
        httpx.WriteError,
        httpx.RemoteProtocolError,
    )
)
_HTTP_STATUS_EXCEPTIONS: tuple[type[BaseException], ...] = (
    (httpx.HTTPStatusError, httpx2.HTTPStatusError)
    if httpx2 is not None
    else (httpx.HTTPStatusError,)
)


def _classify_http_status(status: int, body: str) -> tuple[str, str]:
    if status == 401:
        return ("INVALID_KEY", ERROR_USER_MESSAGES["INVALID_KEY"])
    if status == 403:
        if "api key" in body or "permission" in body or "credential" in body:
            return ("INVALID_KEY", ERROR_USER_MESSAGES["INVALID_KEY"])
        return ("PROVIDER_CLIENT_ERROR", ERROR_USER_MESSAGES["PROVIDER_CLIENT_ERROR"])
    if status == 429:
        return ("RATE_LIMITED", ERROR_USER_MESSAGES["RATE_LIMITED"])
    if status in (400, 422):
        if "api key" in body or "api_key" in body:
            return ("INVALID_KEY", ERROR_USER_MESSAGES["INVALID_KEY"])
        if "policy" in body or "safety" in body or "blocked" in body:
            return ("CONTENT_POLICY", ERROR_USER_MESSAGES["CONTENT_POLICY"])
        return ("PROVIDER_CLIENT_ERROR", ERROR_USER_MESSAGES["PROVIDER_CLIENT_ERROR"])
    if 400 <= status < 500:
        return ("PROVIDER_CLIENT_ERROR", ERROR_USER_MESSAGES["PROVIDER_CLIENT_ERROR"])
    if 500 <= status < 600:
        return ("PROVIDER_SERVER_ERROR", ERROR_USER_MESSAGES["PROVIDER_SERVER_ERROR"])
    return ("PROVIDER_SERVER_ERROR", ERROR_USER_MESSAGES["PROVIDER_SERVER_ERROR"])


def classify_provider_error(exc: Exception) -> tuple[str, str]:
    """Map provider SDK and HTTP exceptions to stable error codes and user-safe messages."""
    if isinstance(exc, _TIMEOUT_EXCEPTIONS):
        return ("TIMEOUT", ERROR_USER_MESSAGES["TIMEOUT"])

    if isinstance(exc, _NETWORK_EXCEPTIONS):
        return ("NETWORK", ERROR_USER_MESSAGES["NETWORK"])

    if isinstance(exc, _HTTP_STATUS_EXCEPTIONS):
        response = getattr(exc, "response", None)
        if response is not None:
            body = (getattr(response, "text", "") or "").lower()
            return _classify_http_status(response.status_code, body)

    if isinstance(exc, genai_errors.APIError):
        body = " ".join(filter(None, [exc.message, exc.status])).lower()
        return _classify_http_status(exc.code or 500, body)

    return ("PROVIDER_SERVER_ERROR", ERROR_USER_MESSAGES["PROVIDER_SERVER_ERROR"])
