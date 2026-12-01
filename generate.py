import asyncio
import io
import json
import os
import random
import re
import subprocess
import time
import urllib.parse
import zipfile
from pathlib import Path

import edge_tts
import googleapiclient.discovery
import requests
from google import genai
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.http import MediaFileUpload

WORK_DIR = Path("build_story")
WORK_DIR.mkdir(exist_ok=True)

YT_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]

COMIC_QUERIES = [
    "collection:comics AND mediatype:texts AND (mystery OR horror OR sci-fi OR superhero OR detective)",
    "collection:comics AND mediatype:texts AND (adventure OR space OR thriller OR fantasy)",
    "collection:comics AND mediatype:texts",
]


def require_env(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if not val:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return val


def fetch_and_extract_comic() -> tuple[dict, list[Path]]:
    """Fetches a public-domain comic from Internet Archive (supports loose images AND .cbz/.zip archives)."""
    headers = {"User-Agent": "Mozilla/5.0"}

    for query in COMIC_QUERIES:
        search_url = (
            "https://archive.org/advancedsearch.php?"
            f"q={urllib.parse.quote(query)}"
            "&fl[]=identifier,title,description,year"
            "&sort[]=downloads+desc"
            "&rows=60&page=1&output=json"
        )
        print(f"Searching Internet Archive comics: {query}...", flush=True)
        try:
            resp = requests.get(search_url, headers=headers, timeout=25)
            resp.raise_for_status()
            docs = resp.json().get("response", {}).get("docs", [])
            random.shuffle(docs)
        except Exception as exc:
            print(f"Search query failed: {exc}", flush=True)
            continue

        for doc in docs[:25]:
            identifier = doc.get("identifier")
            if not identifier:
                continue
            meta_url = f"https://archive.org/metadata/{identifier}"
            try:
                meta_resp = requests.get(meta_url, headers=headers, timeout=20)
                meta_resp.raise_for_status()
                files = meta_resp.json().get("files", [])

                # Option A: Loose image files directly in metadata
                page_files = sorted(
                    [
                        f["name"]
                        for f in files
                        if f.get("name", "").lower().endswith((".jpg", ".jpeg", ".png"))
                        and "thumb" not in f.get("name", "").lower()
                    ]
                )
                if len(page_files) >= 5:
                    chosen = page_files[1:5]
                    downloaded = []
                    for idx, fname in enumerate(chosen, start=1):
                        url = f"https://archive.org/download/{identifier}/{urllib.parse.quote(fname)}"
                        r = requests.get(url, headers=headers, timeout=30)
                        r.raise_for_status()
                        out_p = WORK_DIR / f"comic_page_{idx}.jpg"
                        out_p.write_bytes(r.content)
                        downloaded.append(out_p)
                    return (
                        {
                            "identifier": identifier,
                            "title": str(doc.get("title", "Classic Golden Age Comic")),
                            "year": str(doc.get("year", "1940s")),
                            "description": str(doc.get("description", ""))[:500],
                        },
                        downloaded,
                    )

                # Option B: .cbz or .zip comic archive (standard Comic Book Plus format)
                archives = [
                    f
                    for f in files
                    if f.get("name", "").lower().endswith((".cbz", ".zip"))
                    and int(f.get("size", 0) or 0) < 80_000_000  # keep under 80MB for fast download
                ]
                if archives:
                    arc_name = archives[0]["name"]
                    arc_url = f"https://archive.org/download/{identifier}/{urllib.parse.quote(arc_name)}"
                    print(f"Downloading comic archive {identifier}/{arc_name}...", flush=True)
                    arc_resp = requests.get(arc_url, headers=headers, timeout=60)
                    arc_resp.raise_for_status()

                    with zipfile.ZipFile(io.BytesIO(arc_resp.content)) as zf:
                        img_entries = sorted(
                            [
                                name
                                for name in zf.namelist()
                                if name.lower().endswith((".jpg", ".jpeg", ".png"))
                                and not name.startswith("__MACOSX")
                            ]
                        )
                        if len(img_entries) >= 5:
                            chosen_entries = img_entries[1:5]
                            downloaded = []
                            for idx, entry in enumerate(chosen_entries, start=1):
                                out_p = WORK_DIR / f"comic_page_{idx}.jpg"
                                out_p.write_bytes(zf.read(entry))
                                downloaded.append(out_p)
                            return (
                                {
                                    "identifier": identifier,
                                    "title": str(doc.get("title", "Classic Golden Age Comic")),
                                    "year": str(doc.get("year", "1940s")),
                                    "description": str(doc.get("description", ""))[:500],
                                },
                                downloaded,
                            )
            except Exception as exc:
                print(f"Skipping comic {identifier}: {exc}", flush=True)

    raise RuntimeError("Could not find a public-domain comic issue with readable pages.")
