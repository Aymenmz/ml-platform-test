"""Model store: models are imported from a URL and loaded on demand."""
import os
import pickle
import urllib.request
import urllib.parse
import shutil

MODELS_DIR = os.environ.get("MODELS_DIR", "models")


def import_model(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("only http(s) model URLs are allowed")
    name = os.path.basename(parsed.path).split(".")[0]
    os.makedirs(MODELS_DIR, exist_ok=True)
    dest = os.path.join(MODELS_DIR, name + ".pkl")
    with urllib.request.build_opener().open(url) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out)
    return name


def load(name: str):
    with open(os.path.join(MODELS_DIR, name + ".pkl"), "rb") as f:
        return pickle.load(f)


def predict(name: str, rows: list[dict]):
    return list(load(name).predict(rows))
