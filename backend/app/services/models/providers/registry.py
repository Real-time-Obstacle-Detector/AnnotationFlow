"""Provider lookup by name. Tests replace entries with a fake."""

from __future__ import annotations

from app.services.models.providers.base import ModelProvider, ProviderError
from app.services.models.providers.http import GitHubReleaseProvider, HuggingFaceProvider, UrlProvider
from app.services.models.providers.kaggle import KaggleProvider

PROVIDERS: dict[str, type[ModelProvider]] = {
    "huggingface": HuggingFaceProvider,
    "kaggle": KaggleProvider,
    "github": GitHubReleaseProvider,
    "url": UrlProvider,
}

AUTH_HELP = {
    "huggingface": "https://huggingface.co/settings/tokens",
    "kaggle": "https://www.kaggle.com/settings",
}


def get_provider(name: str) -> ModelProvider:
    """A provider instance.

    Raises:
        ProviderError: For an unknown platform name.
    """
    if name not in PROVIDERS:
        raise ProviderError(f"Unknown platform '{name}'.")
    return PROVIDERS[name]()
