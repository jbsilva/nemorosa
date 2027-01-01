"""Tests for what every torrent client shares."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from nemorosa.clients.client_common import ClientTorrentFile, ClientTorrentInfo
from nemorosa.clients.qbittorrent import QBittorrentClient

RED = "flacsfor.me"
OPS = "home.opsfet.ch"


def album(
    infohash: str, tracker: str, progress: float, files: int
) -> ClientTorrentInfo:
    """One copy of the same album, as the client reports it."""
    return ClientTorrentInfo(
        hash=infohash,
        name="Album",
        progress=progress,
        total_size=files,
        files=[
            ClientTorrentFile(name=f"Album/{i}.flac", size=1, progress=progress)
            for i in range(files)
        ],
        trackers=[f"https://{tracker}/announce"],
    )


@pytest.fixture
def client() -> QBittorrentClient:
    """A client without its configuration, which lets every torrent through."""
    instance = QBittorrentClient.__new__(QBittorrentClient)
    instance._should_include_torrent = MagicMock(return_value=True)
    instance.get_existing_trackers = AsyncMock(return_value={RED})
    instance.scheduler = MagicMock()
    return instance


def test_filter_log_has_no_passkey(caplog: pytest.LogCaptureFixture) -> None:
    """An announce URL holds the passkey, so only its host is logged."""
    client = QBittorrentClient.__new__(QBittorrentClient)
    torrent = MagicMock(trackers=["https://flacsfor.me/SECRET/announce"])

    with patch("nemorosa.clients.client_common.config") as mock_config:
        mock_config.cfg.global_config.check_trackers = ["home.opsfet.ch"]
        with caplog.at_level("DEBUG", logger="nemorosa"):
            assert client._should_include_torrent(torrent) is False

    assert "flacsfor.me" in caplog.text
    assert "SECRET" not in caplog.text


class TestStillDownloading:
    """A torrent that is still downloading is not searched for."""

    @pytest.mark.anyio
    @pytest.mark.parametrize(("progress", "found"), [(0.999, False), (1.0, True)])
    async def test_webhook_waits_for_the_download(
        self, client: QBittorrentClient, progress: float, found: bool
    ) -> None:
        client.get_torrent_info = AsyncMock(return_value=album("a", RED, progress, 2))

        torrent = await client.get_single_torrent("a", {OPS})

        assert (torrent is not None) is found
        # A client sends only the fields it is asked for, and no progress reads 0%.
        assert "progress" in client.get_torrent_info.call_args.kwargs["fields"]

    @pytest.mark.anyio
    async def test_sweep_leaves_it_for_later(self, client: QBittorrentClient) -> None:
        client.get_torrents = AsyncMock(return_value=[album("a", RED, 0.999, 2)])

        assert await client.get_filtered_torrents([RED, OPS]) == {}
        assert "progress" in client.get_torrents.call_args.kwargs["fields"]

    @pytest.mark.anyio
    async def test_sweep_prefers_the_complete_copy(
        self, client: QBittorrentClient
    ) -> None:
        """The other copy has fewer files, and still counts for its tracker."""
        copies = [album("whole", RED, 1.0, 3), album("partial", OPS, 0.4, 1)]
        client.get_torrents = AsyncMock(return_value=copies)

        found = await client.get_filtered_torrents([RED, OPS, "tracker.libble.me"])

        assert found["Album"].hash == "whole"
        assert found["Album"].existing_target_trackers == {RED, OPS}
