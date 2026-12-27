import re
import tempfile
from urllib.parse import urljoin, urlparse

import httpx
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from app.config import MAX_DOWNLOAD_BYTES
from app.models.schemas import Dataset, DatasetSource


ALLOWED_INITIAL_HOSTS = {"archive.ics.uci.edu", "huggingface.co", "www.openml.org"}
ALLOWED_REDIRECT_HOSTS = ALLOWED_INITIAL_HOSTS | {
    "storage.googleapis.com", "cdn-lfs.huggingface.co", "cas-bridge.xethub.hf.co",
}


async def download(dataset: Dataset) -> StreamingResponse:
    if dataset.source == DatasetSource.HUGGINGFACE and not dataset.download_url:
        raise HTTPException(501, "Hugging Face provides a dataset page; a verified direct file URL is not available.")
    if not dataset.download_url:
        raise HTTPException(501, "This dataset provider does not expose a verified direct download URL.")
    url = dataset.download_url
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_INITIAL_HOSTS:
        raise HTTPException(400, "Download URL is not from a supported provider.")

    client = httpx.AsyncClient(follow_redirects=False, timeout=30)
    try:
        upstream = await client.send(client.build_request("GET", url), stream=True)
        for _ in range(3):
            if upstream.status_code not in {301, 302, 303, 307, 308}:
                break
            location = upstream.headers.get("location")
            redirected_url = urljoin(str(upstream.url), location or "")
            redirected = urlparse(redirected_url)
            if redirected.scheme != "https" or redirected.hostname not in ALLOWED_REDIRECT_HOSTS:
                await upstream.aclose()
                raise HTTPException(502, "Provider redirected to an unsupported download host.")
            await upstream.aclose()
            upstream = await client.send(client.build_request("GET", redirected_url), stream=True)
        if upstream.status_code in {301, 302, 303, 307, 308}:
            await upstream.aclose()
            raise HTTPException(502, "Provider redirected too many times.")
        upstream.raise_for_status()
    except HTTPException:
        await client.aclose()
        raise
    except httpx.HTTPError as exc:
        await client.aclose()
        raise HTTPException(502, "The provider could not deliver this dataset download.") from exc

    length = upstream.headers.get("content-length")
    if length and length.isdigit() and int(length) > MAX_DOWNLOAD_BYTES:
        await upstream.aclose()
        await client.aclose()
        raise HTTPException(413, "Dataset exceeds the 100 MB download limit.")

    media_type = upstream.headers.get("content-type", "application/octet-stream")
    filename = re.sub(r"[^A-Za-z0-9._-]", "-", dataset.id)[:100] or "dataset"
    buffered = tempfile.SpooledTemporaryFile(max_size=1024 * 1024, mode="w+b")
    count = 0
    try:
        async for chunk in upstream.aiter_bytes():
            count += len(chunk)
            if count > MAX_DOWNLOAD_BYTES:
                raise HTTPException(413, "Dataset exceeds the 100 MB download limit.")
            buffered.write(chunk)
    except HTTPException:
        buffered.close()
        raise
    except httpx.HTTPError as exc:
        buffered.close()
        raise HTTPException(502, "The provider interrupted this dataset download.") from exc
    finally:
        await upstream.aclose()
        await client.aclose()
    buffered.seek(0)

    def chunks():
        try:
            while chunk := buffered.read(64 * 1024):
                yield chunk
        finally:
            buffered.close()

    return StreamingResponse(
        chunks(),
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}.bin"'},
    )
