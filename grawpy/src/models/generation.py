"""Inference against a model deployed in an Azure AI Foundry project."""

import os
from pathlib import Path

from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[3] / ".env")


def generate(query: str, system_prompt: str | None = None) -> str:
    """Return the model's response to `query`."""
    endpoint = os.environ["FOUNDRY_PROJECT_ENDPOINT"]
    model = os.environ["GENERATION_MODEL"]

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": query})

    with (
        DefaultAzureCredential() as credential,
        AIProjectClient(endpoint=endpoint, credential=credential) as project,
        project.get_openai_client() as client,
    ):
        response = client.chat.completions.create(model=model, messages=messages)
    return response.choices[0].message.content


if __name__ == "__main__":
    import sys

    print(generate(" ".join(sys.argv[1:]) or "Hello!"))
