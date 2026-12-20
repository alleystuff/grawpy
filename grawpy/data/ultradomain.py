"""Download the UltraDomain subsets (Qian et al., 2024) and read their records."""

import json
import shutil
import urllib.request
from collections.abc import Iterable, Iterator
from pathlib import Path

import pandas as pd

HF_URL = "https://huggingface.co/datasets/TommyChien/UltraDomain/resolve/main/{subset}.jsonl"
DATA_DIR = Path(__file__).resolve().parent / "ultradomain"

# The ten subsets used in the QAFD-RAG evaluation protocol.
SUBSETS = (
    "agriculture",
    "biology",
    "cooking",
    "history",
    "legal",
    "mathematics",
    "mix",
    "music",
    "philosophy",
    "physics",
)


def subset_path(subset: str) -> Path:
    if subset not in SUBSETS:
        raise ValueError(f"Unknown subset {subset!r}; expected one of {SUBSETS}")
    return DATA_DIR / f"{subset}.jsonl"


def download(subsets: tuple[str, ...] = SUBSETS, force: bool = False) -> None:
    """Download the given subsets into grawpy/data/ultradomain, skipping existing files."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for subset in subsets:
        path = subset_path(subset)
        if path.exists() and not force:
            continue
        print(f"Downloading {subset} ...")
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(HF_URL.format(subset=subset)) as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        tmp.rename(path)


def iter_records(subset: str) -> Iterator[dict]:
    """Lazily yield records of a subset, downloading it first if missing."""
    path = subset_path(subset)
    if not path.exists():
        download((subset,))
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def get_records(subset: str) -> list[dict]:
    """Return all records of a subset (keys: input, context, answers, length, dataset, label, _id)."""
    return list(iter_records(subset))


def load_ultradomain(subsets: Iterable[str] | str = SUBSETS) -> pd.DataFrame:
    """Load one or more subsets into a DataFrame with an added `subset` column."""
    if isinstance(subsets, str):
        subsets = (subsets,)
    frames = [pd.DataFrame(get_records(s)).assign(subset=s) for s in subsets]
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    download()
    for name in SUBSETS:
        print(name, len(get_records(name)))
