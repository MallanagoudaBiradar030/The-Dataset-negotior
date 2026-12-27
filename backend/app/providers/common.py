import asyncio
import logging

import httpx

logger = logging.getLogger(__name__)

async def get_with_retries(
    client: httpx.AsyncClient,
    url: str,
    *,
    attempts: int = 3,
    **kwargs,
) -> httpx.Response:
    for attempt in range(attempts):
        try:
            response = await client.get(url, **kwargs)
        except httpx.RequestError:
            if attempt + 1 == attempts:
                raise
            await asyncio.sleep(0.2 * (2**attempt))
            continue
        status_code = getattr(response, "status_code", 200)
        if status_code not in {429, 500, 502, 503, 504} or attempt + 1 == attempts:
            return response
        retry_after = getattr(response, "headers", {}).get("retry-after")
        try:
            delay = min(float(retry_after), 2.0) if retry_after else 0.2 * (2**attempt)
        except ValueError:
            delay = 0.2 * (2**attempt)
        await asyncio.sleep(max(0.0, delay))
    raise RuntimeError("Provider request retry limit reached.")


async def gather_provider_records(awaitables, provider: str):
    results = await asyncio.gather(*awaitables, return_exceptions=True)
    records = []
    for result in results:
        if isinstance(result, asyncio.CancelledError):
            raise result
        if isinstance(result, Exception):
            logger.warning(
                "Skipped malformed %s dataset response (%s)",
                provider,
                type(result).__name__,
            )
        elif result is not None:
            records.append(result)
    return records
