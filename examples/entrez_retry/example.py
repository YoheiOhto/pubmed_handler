"""Entrez の照会回数を共有し、待ち時間と再試行を記録する"""
from urllib.error import HTTPError


def fetch(ids, limiter, attempts, record):
    """Supply a pyrate_limiter Limiter with a shared SQLite bucket, one process per client."""
    from Bio import Entrez
    from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_random_exponential

    jitter = wait_random_exponential()

    def wait(state):
        headers = state.outcome.exception().headers
        value = headers.get("Retry-After", "")
        if not value.isdecimal() and value:
            from datetime import datetime, timezone
            from email.utils import parsedate_to_datetime
            return max(0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
        return max(float(value or 0), jitter(state))

    def transient(exc):
        return isinstance(exc, HTTPError) and (exc.code == 429 or 500 <= exc.code < 600)

    previous = Entrez.max_tries
    try:
        Entrez.max_tries = 1
        for attempt in Retrying(stop=stop_after_attempt(attempts), retry=retry_if_exception(transient),
                                wait=wait, before_sleep=record, reraise=True):
            with attempt:
                if not limiter.try_acquire("ncbi"):
                    raise RuntimeError("rate limit reached")
                with Entrez.efetch(db="pubmed", id=ids, retmode="xml") as handle:
                    return handle.read()
    finally:
        Entrez.max_tries = previous
