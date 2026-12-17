#!/usr/bin/env python3
"""Resumable YouTube upload using OAuth user credentials from GitHub Secrets."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

UPLOAD_URL = "https://youtube.googleapis.com/upload/youtube/v3/videos"
SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
CHUNK_SIZE = 8 * 1024 * 1024
MAX_RETRIES = 5


class UploadError(RuntimeError):
    """Raised when a YouTube upload cannot be completed."""


def _get_session():
    values = {
        "client_id": os.environ.get("YOUTUBE_CLIENT_ID", "").strip(),
        "client_secret": os.environ.get("YOUTUBE_CLIENT_SECRET", "").strip(),
        "refresh_token": os.environ.get("YOUTUBE_REFRESH_TOKEN", "").strip(),
    }
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise UploadError("Missing YouTube secrets: " + ", ".join(missing))

    from google.auth.transport.requests import AuthorizedSession
    from google.oauth2.credentials import Credentials

    credentials = Credentials(
        token=None,
        refresh_token=values["refresh_token"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=values["client_id"],
        client_secret=values["client_secret"],
        scopes=SCOPES,
    )
    return AuthorizedSession(credentials)


def _range_offset(response) -> int | None:
    header = response.headers.get("Range", "")
    match = re.search(r"bytes\s*=*\s*0-(\d+)", header, flags=re.IGNORECASE)
    return int(match.group(1)) + 1 if match else None


def _query_status(session, location: str, total_size: int):
    response = session.put(
        location,
        headers={
            "Content-Range": f"bytes */{total_size}",
            "Content-Length": "0",
        },
        timeout=60,
    )
    if response.status_code in (200, 201):
        return None, response
    if response.status_code == 308:
        return _range_offset(response), None
    if response.status_code == 404:
        raise UploadError("Resumable upload session expired")
    raise UploadError(f"Upload status query failed with HTTP {response.status_code}")


def _finished_result(response):
    try:
        data = response.json()
    except ValueError as exc:
        raise UploadError("YouTube returned an invalid upload response") from exc
    video_id = data.get("id")
    if not video_id:
        raise UploadError("YouTube response did not include a video id")
    return {
        "id": video_id,
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "privacyStatus": data.get("status", {}).get("privacyStatus"),
    }


def upload_video(video_path: Path, metadata: dict[str, Any], privacy: str) -> dict[str, Any]:
    total_size = video_path.stat().st_size
    if total_size == 0:
        raise UploadError("Refusing to upload an empty video file")
    if privacy not in ("private", "unlisted", "public"):
        raise UploadError(f"Invalid privacy status: {privacy}")

    import requests

    session = _get_session()

    body = {
        "snippet": {
            "title": metadata["title"],
            "description": metadata["description"],
            "tags": metadata.get("tags", []),
            "categoryId": str(metadata.get("categoryId", "28")),
            "defaultLanguage": "en",
            "defaultAudioLanguage": "en",
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": False,
        },
    }

    init_response = session.post(
        UPLOAD_URL,
        params={"uploadType": "resumable", "part": "snippet,status"},
        headers={
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Type": "video/mp4",
            "X-Upload-Content-Length": str(total_size),
        },
        json=body,
        timeout=60,
    )
    if init_response.status_code >= 500:
        time.sleep(2)
        init_response = session.post(
            UPLOAD_URL,
            params={"uploadType": "resumable", "part": "snippet,status"},
            headers={
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Type": "video/mp4",
                "X-Upload-Content-Length": str(total_size),
            },
            json=body,
            timeout=60,
        )
    if init_response.status_code not in (200, 201):
        raise UploadError(
            f"Could not start upload session: HTTP {init_response.status_code} "
            f"{init_response.text[:400]}"
        )

    location = init_response.headers.get("Location")
    if not location:
        raise UploadError("YouTube upload response did not include a session URL")

    offset = 0
    retry = 0
    with video_path.open("rb") as handle:
        while offset < total_size:
            handle.seek(offset)
            chunk = handle.read(CHUNK_SIZE)
            if not chunk:
                raise UploadError("Upload stopped before all bytes were sent")
            end = offset + len(chunk) - 1

            try:
                response = session.put(
                    location,
                    data=chunk,
                    headers={
                        "Content-Type": "video/mp4",
                        "Content-Length": str(len(chunk)),
                        "Content-Range": f"bytes {offset}-{end}/{total_size}",
                    },
                    timeout=120,
                )
            except requests.RequestException as exc:
                if retry >= MAX_RETRIES:
                    raise UploadError(f"Upload failed after {MAX_RETRIES} retries: {exc}") from exc
                queried_offset, finished = _query_status(session, location, total_size)
                if finished is not None:
                    return _finished_result(finished)
                offset = queried_offset if queried_offset is not None else offset
                retry += 1
                time.sleep(min(2**retry, 16))
                continue

            if response.status_code in (200, 201):
                return _finished_result(response)

            if response.status_code == 308:
                next_offset = _range_offset(response)
                if next_offset is None:
                    next_offset, finished = _query_status(session, location, total_size)
                    if finished is not None:
                        return _finished_result(finished)
                if next_offset is None or next_offset <= offset:
                    retry += 1
                    if retry > MAX_RETRIES:
                        raise UploadError("Upload session did not advance")
                    time.sleep(min(2**retry, 16))
                    continue
                offset = next_offset
                retry = 0
                print(f"Upload resumed at byte {offset}", flush=True)
                continue

            if response.status_code in (500, 502, 503, 504) and retry < MAX_RETRIES:
                queried_offset, finished = _query_status(session, location, total_size)
                if finished is not None:
                    return _finished_result(finished)
                offset = queried_offset if queried_offset is not None else offset
                retry += 1
                time.sleep(min(2**retry, 16))
                continue

            raise UploadError(
                f"Upload failed with HTTP {response.status_code}: {response.text[:400]}"
            )

    raise UploadError("Upload loop ended without a success response")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--title", required=True)
    parser.add_argument("--description", default="")
    parser.add_argument("--tags", default="")
    parser.add_argument("--privacy", default="private")
    args = parser.parse_args()
    tags = [tag.strip() for tag in args.tags.split(",") if tag.strip()]
    result = upload_video(
        Path(args.video),
        {
            "title": args.title,
            "description": args.description,
            "tags": tags,
        },
        args.privacy,
    )
    print(json.dumps(result, indent=2))
