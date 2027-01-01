"""Unit tests for the errors and rate limits of every JSON site."""

import json
import math
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import (
    ClientPayloadError,
    InvalidURL,
    ServerDisconnectedError,
    TooManyRedirects,
)

from nemorosa.core.searcher import TorrentSearcher
from nemorosa.trackers import (
    GazelleGamesNet,
    GazelleJSONAPI,
    RequestException,
    api_common,
    get_api_instance,
)
from nemorosa.trackers.api_common import RateLimitedException
from nemorosa.trackers.orpheus import OrpheusAPI

pytestmark = pytest.mark.anyio

BROWSE = {
    "results": [
        {"groupName": "Gira", "torrents": [{"torrentId": 99550, "size": 252404618}]}
    ]
}


class FakeResponse:
    """The part of an aiohttp response that request() reads."""

    def __init__(self, status: int, body: bytes, headers: dict[str, str]) -> None:
        self.status = status
        self.headers = headers
        self.content = MagicMock()
        self.content.iter_chunked = self._chunks
        self._body = body

    async def _chunks(self, _size: int):
        yield self._body

    async def __aenter__(self) -> "FakeResponse":
        return self

    async def __aexit__(self, *_: object) -> None:
        return None


def ok(response: Any) -> FakeResponse:
    body = {"status": "success", "response": response}
    return FakeResponse(200, json.dumps(body).encode(), {})


def failure(status: int, error: str, **headers: str) -> FakeResponse:
    body = {"status": "failure", "error": error}
    headers = {k.replace("_", "-"): v for k, v in headers.items()}
    return FakeResponse(status, json.dumps(body).encode(), headers)


JSON_SITES = [
    "https://redacted.sh",
    "https://orpheus.network",
    "https://libble.me",
]
every_json_site = pytest.mark.parametrize("server", JSON_SITES)


@pytest.fixture
async def api(monkeypatch: pytest.MonkeyPatch, server: str):
    """The API as the config builds it, with the network replaced."""
    instance = get_api_instance(server, api_key="secret")
    assert isinstance(instance, GazelleJSONAPI | GazelleGamesNet)
    monkeypatch.setattr(instance, "_rate_limiter", AsyncMock())
    monkeypatch.setattr(instance.client, "get", MagicMock())
    monkeypatch.setattr(api_common.anyio, "sleep", AsyncMock())
    if isinstance(instance, OrpheusAPI):
        # These tests are not about the budget, so leave its catalog out.
        instance._catalog_expires = math.inf
    yield instance
    await instance.close()


def answer(
    api: GazelleJSONAPI | GazelleGamesNet, *responses: FakeResponse | Exception
) -> None:
    api.client.get.side_effect = responses  # type: ignore[attr-defined]


class TestSearch:
    """A miss is an empty result, and an error is not."""

    @pytest.mark.parametrize("server", [*JSON_SITES, "https://gazellegames.net"])
    @pytest.mark.parametrize(
        ("status", "error"),
        [(401, "Invalid API token"), (403, "disabled"), (503, "unavailable")],
    )
    async def test_refused_search_is_not_finished(
        self, api: GazelleJSONAPI, sample_details: MagicMock, status: int, error: str
    ) -> None:
        """search_success is what decides whether the search is recorded."""
        # One for the filename and one for the fallback, so that the only error
        # here is the site's own.
        answer(api, failure(status, error), failure(status, error))
        result = await TorrentSearcher().search_torrent_match(sample_details, api, None)
        assert result.torrent_id is None
        assert result.search_success is False

    @every_json_site
    @pytest.mark.parametrize(
        "error",
        [
            "bad parameters",
            "bad hash parameter",
            "bad id parameter",
            "torrent not found",
        ],
    )
    async def test_unknown_hash_is_a_miss(
        self, api: GazelleJSONAPI, error: str
    ) -> None:
        answer(api, failure(400, error))
        assert await api.search_torrent_by_hash("0" * 40) is None


@every_json_site
class TestFileList:
    """An empty file list means that the torrent is gone, not an error."""

    async def test_deleted_torrent_has_no_files(self, api: GazelleJSONAPI) -> None:
        answer(api, failure(400, "bad id parameter"))
        assert await api.get_torrent_fdict(1) == {}

    async def test_refused_lookup_raises(self, api: GazelleJSONAPI) -> None:
        answer(api, failure(503, "unavailable"))
        with pytest.raises(RequestException, match="unavailable"):
            await api.get_torrent_fdict(1)


@every_json_site
class TestRateLimit:
    """Retry-After is honoured, within reason."""

    async def test_waits_then_retries(self, api: GazelleJSONAPI) -> None:
        limited = failure(429, "Rate limit exceeded", Retry_After="7")
        answer(api, limited, ok(BROWSE))
        assert len(await api.search_torrent_by_filename("a.flac")) == 1
        # Orpheus waits a little longer after this one.
        first = api_common.anyio.sleep.await_args_list[0]  # type: ignore[attr-defined]
        assert first.args == (7.0,)

    @pytest.mark.parametrize("headers", [{}, {"Retry_After": "3600"}])
    async def test_gives_up_on_a_quota(
        self, api: GazelleJSONAPI, headers: dict[str, str]
    ) -> None:
        answer(api, failure(429, "limit reached", **headers))
        with pytest.raises(RateLimitedException):
            await api.search_torrent_by_filename("a.flac")
        api_common.anyio.sleep.assert_not_awaited()  # type: ignore[attr-defined]

    async def test_stops_retrying(self, api: GazelleJSONAPI) -> None:
        answer(api, *[failure(429, "slow down", Retry_After="1") for _ in range(9)])
        with pytest.raises(RequestException):
            await api.search_torrent_by_filename("a.flac")
        assert api.client.get.call_count == 3  # type: ignore[attr-defined]


@every_json_site
class TestConnectionFailure:
    """A dropped connection says nothing about the torrent, so ask again."""

    @pytest.mark.parametrize(
        "error",
        [TimeoutError(), ServerDisconnectedError(), ClientPayloadError("cut short")],
    )
    async def test_retries(self, api: GazelleJSONAPI, error: Exception) -> None:
        answer(api, error, error, ok(BROWSE))
        assert len(await api.search_torrent_by_filename("a.flac")) == 1

    async def test_gives_up(self, api: GazelleJSONAPI) -> None:
        answer(api, *[TimeoutError() for _ in range(9)])
        with pytest.raises(RequestException, match="TimeoutError"):
            await api.search_torrent_by_filename("a.flac")
        assert api.client.get.call_count == 3  # type: ignore[attr-defined]


@pytest.mark.parametrize("server", ["https://gazellegames.net"])
class TestKeysStayOutOfErrors:
    """Errors are logged, and a download link holds the authkey and passkey."""

    @pytest.mark.parametrize("kind", ["timeout", "redirects", "invalid"])
    async def test_download_error(self, api: GazelleGamesNet, kind: str) -> None:
        api.authkey, api.passkey = "AUTHKEY", "PASSKEY"
        url = api.get_torrent_link(1)
        request = MagicMock(real_url=url)
        error = {
            "timeout": TimeoutError(f"Connection timeout to host {url}"),
            "redirects": TooManyRedirects(request, ()),
            "invalid": InvalidURL(url),
        }[kind]
        assert "PASSKEY" in str(error)
        answer(api, error, error, error)

        with pytest.raises(Exception, match=type(error).__name__) as caught:
            await api.download_torrent(1)

        assert "KEY" not in str(caught.value)


@pytest.fixture
def sample_details() -> MagicMock:
    details = MagicMock()
    details.fdict = {"01 - Track.flac": 1024}
    details.total_size = 1024
    return details
