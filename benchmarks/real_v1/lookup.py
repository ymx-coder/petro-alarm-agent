"""Look up a historical NOAA record with the same retrieval and evidence selection path."""

import argparse
import json
import os
from pathlib import Path

from incidents import OPTIONS, choose, prompt, search_by_vector, vectors
from noaa import digest, load

from petro_alarm_agent.adapters.embeddings import OpenAICompatibleEmbeddingClient


def lookup(source, directory, title):
    if not title.strip() or len(title) > 200:
        raise ValueError("Enter a short description (1 to 200 characters)")
    docs, _ = load(source)
    matrix = vectors(directory / "vectors/documents.npy", docs)
    encoder = OpenAICompatibleEmbeddingClient(
        base_url=os.environ["EMBEDDING_BASE_URL"],
        api_key="",
        model="BAAI/bge-m3",
        dimension=1024,
        timeout_seconds=180,
        strict=True,
        max_retries=0,
    )
    query = encoder.embed_query(title)
    candidates = search_by_vector(docs, matrix, [query])[0]
    order = sorted(candidates, key=lambda key: digest(title + "\n" + docs[key]))
    response = choose(prompt(title, [docs[key] for key in order]))
    answer = response["reply"].strip()
    if answer not in set(OPTIONS + "Z"):
        raise ValueError("Qwen returned an invalid selection")
    selected = order[OPTIONS.index(answer)] if answer != "Z" else None

    def url(key):
        return "https://incidentnews.noaa.gov/incident/" + key

    return {
        "archive": "NOAA IncidentNews",
        "source": url(selected) if selected else None,
        "excerpt": docs[selected][:250] if selected else None,
        "candidates": [url(key) for key in candidates],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("title")
    args = parser.parse_args()
    print(json.dumps(lookup(args.csv, args.output, args.title), ensure_ascii=False, indent=2))
