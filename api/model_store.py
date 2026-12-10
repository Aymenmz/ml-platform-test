"""Model store: models are imported from a URL and loaded on demand."""
import os
import pickle
import urllib.request
import re
import urllib.parse
import requests

MODELS_DIR = os.environ.get("MODELS_DIR", "models")


def import_model(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("only http(s) URLs are allowed")
    name = os.path.basename(parsed.path).split(".")[0]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError("invalid model name")
    os.makedirs(MODELS_DIR, exist_ok=True)
    resp = requests.get(url, stream=True, timeout=30)
    resp.raise_for_status()
    with open(os.path.join(MODELS_DIR, name + ".pkl"), "wb") as out:
        for chunk in resp.iter_content(65536):
            out.write(chunk)
    return name


def load(name: str):
    with open(os.path.join(MODELS_DIR, name + ".pkl"), "rb") as f:
        return pickle.load(f)


def predict(name: str, rows: list[dict]):
    return list(load(name).predict(rows))
