"""
Downloads every chunk file belonging to ONE specific Zarr volume
(and its matching .geff file) from the Kaggle competition, instead
of the entire dataset.

Setup:
    pip install kaggle requests

Usage:
    1. Edit TARGET_PREFIXES below if you want a different volume.
    2. Run: python download_one_volume.py
"""

import json
import time
from pathlib import Path

import requests
from requests.auth import HTTPBasicAuth
from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "biohub-cell-tracking-during-development"

# Everything starting with these paths will be downloaded.
# Add the .geff path here too once you see its exact name printed below.
TARGET_PREFIXES = [
    "test/44b6_0113de3b.zarr/",
    # Uncomment below only if you confirm this train .geff actually belongs
    # to the same recording as the test volume above (it may not - test
    # volumes usually have no ground truth, since that's what you're scored on):
    # "train/44b6_0113de3b.geff/",
]

OUT_DIR = Path(r"C:\Users\Admin\Desktop\biohub_data")


def load_credentials():
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    with open(kaggle_json) as f:
        creds = json.load(f)
    return HTTPBasicAuth(creds["username"], creds["key"])


def list_all_files(api: KaggleApi):
    """Kaggle paginates file listings - loop through every page, not just the first.
    Backs off and retries automatically if Kaggle rate-limits us (429)."""
    all_names = []
    page_token = None
    while True:
        print(f"Attempting to list files (page {len(all_names)} files so far)...", flush=True)
        for attempt in range(6):
            try:
                result = api.competition_list_files(COMPETITION, page_token=page_token, page_size=200)
                break
            except Exception as exc:
                if "429" in str(exc) and attempt < 5:
                    wait = 10 * (attempt + 1)
                    print(f"Rate limited by Kaggle - waiting {wait}s before retrying...", flush=True)
                    time.sleep(wait)
                else:
                    raise
        for f in result.files:
            all_names.append(f.name if hasattr(f, "name") else str(f.ref))
        page_token = getattr(result, "nextPageToken", None) or getattr(result, "next_page_token", None)
        if not page_token:
            break
        time.sleep(2)  # small pause between pages so we don't trigger the limit again
    return all_names


def download_file(api: KaggleApi, remote_name: str):
    local_path = OUT_DIR / remote_name
    local_path.parent.mkdir(parents=True, exist_ok=True)
    if local_path.exists() and local_path.stat().st_size > 0:
        return "skipped (already downloaded)"

    # Use the same authenticated SDK client that already worked for listing,
    # instead of guessing the raw REST URL (which 404'd on nested paths).
    for attempt in range(6):
        try:
            api.competition_download_file(
                COMPETITION, remote_name, path=str(local_path.parent), quiet=True, force=True
            )
            break
        except Exception as exc:
            if "429" in str(exc) and attempt < 5:
                wait = 10 * (attempt + 1)
                print(f"Rate limited - waiting {wait}s before retrying this file...", flush=True)
                time.sleep(wait)
            else:
                raise
    else:
        raise RuntimeError(f"Gave up downloading {remote_name} after repeated rate limits.")

    # The SDK saves using just the last path segment as the filename inside
    # the target folder - rename it into the exact nested path Zarr expects.
    downloaded_name = remote_name.split("/")[-1]
    downloaded_path = local_path.parent / downloaded_name
    if downloaded_path.exists() and downloaded_path != local_path:
        downloaded_path.replace(local_path)
    return "downloaded"


def main():
    auth = load_credentials()  # noqa: F841 - kept for reference/debugging if needed
    api = KaggleApi()
    api.authenticate()

    print("Fetching the full competition file list (all pages)...", flush=True)
    all_files = list_all_files(api)
    print(f"Total files in competition: {len(all_files)}", flush=True)

    # Show a few example names so you can confirm the .geff path format.
    geff_examples = [n for n in all_files if n.endswith(".geff") or ".geff" in n][:5]
    if geff_examples:
        print("Sample .geff-related entries found:", flush=True)
        for n in geff_examples:
            print("  ", n, flush=True)

    matches = [n for n in all_files if any(n.startswith(p) for p in TARGET_PREFIXES)]
    print(f"Found {len(matches)} files matching the target volume.", flush=True)
    if not matches:
        print("No matches. Check TARGET_PREFIXES against the sample names above.", flush=True)
        return

    for i, name in enumerate(matches, 1):
        status = download_file(api, name)
        print(f"[{i}/{len(matches)}] {status}: {name}", flush=True)
        time.sleep(0.5)

    print("Done. Files saved under:", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()