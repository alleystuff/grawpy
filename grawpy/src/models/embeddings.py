"""Embeddings from a model deployed in an Azure AI Foundry project."""

import os
from pathlib import Path

from urllib.parse import urlparse

from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from dotenv import load_dotenv
from openai import AzureOpenAI

load_dotenv(Path(__file__).resolve().parents[3] / ".env")


def embed(text: str | list[str]) -> list[float] | list[list[float]]:
    """Return the embedding of `text`, or one embedding per string if given a list."""
    # The project's OpenAI route has no embeddings endpoint, so call the resource endpoint directly.
    project_url = urlparse(os.environ["FOUNDRY_PROJECT_ENDPOINT"])
    client = AzureOpenAI(
        azure_endpoint=f"{project_url.scheme}://{project_url.netloc}",
        azure_ad_token_provider=get_bearer_token_provider(
            DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default"
        ),
        api_version="2024-10-21",
    )
    response = client.embeddings.create(model=os.environ["EMBEDDING_MODEL"], input=text)

    vectors = [item.embedding for item in response.data]
    return vectors if isinstance(text, list) else vectors[0]


if __name__ == "__main__":
    import sys

    vector = embed(" ".join(sys.argv[1:]) or "Hello!")
    print(len(vector), vector[:5])
