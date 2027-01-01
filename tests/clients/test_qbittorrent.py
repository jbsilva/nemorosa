"""Tests for QBittorrentClient."""

from pathlib import PurePath
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import anyio
import pytest
import qbittorrentapi

from nemorosa.clients.client_common import TorrentState
from nemorosa.clients.qbittorrent import QBittorrentClient, SyncSnapshot

pytestmark = pytest.mark.anyio


def make_client() -> QBittorrentClient:
    """Build a client with no configuration, to exercise one method alone."""
    client = QBittorrentClient.__new__(QBittorrentClient)
    client.client = MagicMock()
    client._snapshot = SyncSnapshot()
    client._sync_lock = anyio.Lock()
    return client


def conflict() -> qbittorrentapi.Conflict409Error:
    """The error qBittorrent raises when a rename cannot be applied."""
    return qbittorrentapi.Conflict409Error("Conflict")


class TestRenameTorrent:
    """Tests for QBittorrentClient._rename_torrent."""

    async def test_renames_display_name_and_folder(self) -> None:
        """Should rename both the display name and the root folder."""
        client = make_client()

        await client._rename_torrent("hash", "old name", "new name")

        client.client.torrents_rename.assert_called_once_with(
            torrent_hash="hash", new_torrent_name="new name"
        )
        client.client.torrents_rename_folder.assert_called_once_with(
            torrent_hash="hash", old_path="old name", new_path="new name"
        )

    async def test_renames_folder_even_when_display_name_conflicts(self) -> None:
        """Should still rename the folder when the display name is refused.

        The display name is cosmetic; the folder rename is what points the
        torrent at the data already on disk. A conflict on the first must not
        skip the second, or the torrent is left unable to find its files.
        """
        client = make_client()
        client.client.torrents_rename.side_effect = conflict()

        await client._rename_torrent("hash", "old name", "new name")

        client.client.torrents_rename_folder.assert_called_once_with(
            torrent_hash="hash", old_path="old name", new_path="new name"
        )

    async def test_survives_a_folder_conflict(self) -> None:
        """Should not raise when the folder itself cannot be renamed."""
        client = make_client()
        client.client.torrents_rename_folder.side_effect = conflict()

        await client._rename_torrent("hash", "old name", "new name")

        client.client.torrents_rename_folder.assert_called_once()


RED = "https://flacsfor.me/secret/announce"
OPS = "https://home.opsfet.ch/secret/announce"
TARGETS = {"flacsfor.me", "home.opsfet.ch"}


def full_update() -> dict:
    """An answer that holds every torrent: one album on RED, another on OPS."""
    return {
        "rid": 1,
        "full_update": True,
        "torrents": {
            "a": {"name": "Album", "state": "stalledUP"},
            "b": {"name": "Other", "state": "checkingUP"},
        },
        "trackers": {RED: ["a"], OPS: ["b"]},
    }


class TestSync:
    """Tests for what QBittorrentClient keeps from sync/maindata."""

    async def test_finds_trackers_without_listing_every_torrent(self) -> None:
        """Should answer from the sync data, and never ask for a list."""
        client = make_client()
        client.client.sync_maindata.return_value = full_update()

        assert await client.get_existing_trackers("Album", TARGETS) == {"flacsfor.me"}
        client.client.torrents_info.assert_not_called()

    async def test_asks_only_for_changes_after_the_first_time(self) -> None:
        """Should send the last rid, whichever method synced before."""
        client = make_client()
        client.client.sync_maindata.side_effect = [
            full_update(),
            {"rid": 2},
            {"rid": 3},
        ]

        await client.get_existing_trackers("Album", TARGETS)
        await client.get_torrents_for_monitoring({"a"})
        await client.get_existing_trackers("Album", TARGETS)

        rids = [c.kwargs["rid"] for c in client.client.sync_maindata.call_args_list]
        assert rids == [0, 1, 2]

    async def test_sees_a_torrent_added_later(self) -> None:
        """Should merge a cross seed that arrives in a later answer."""
        client = make_client()
        client.client.sync_maindata.side_effect = [
            full_update(),
            {
                "rid": 2,
                "torrents": {"c": {"name": "Album", "state": "stoppedUP"}},
                "trackers": {OPS: ["b", "c"]},
            },
        ]

        await client.get_existing_trackers("Album", TARGETS)

        assert await client.get_existing_trackers("Album", TARGETS) == TARGETS

    async def test_forgets_what_was_removed(self) -> None:
        """Should drop removed torrents and trackers."""
        client = make_client()
        client.client.sync_maindata.side_effect = [
            full_update(),
            {"rid": 2, "torrents_removed": ["a"], "trackers_removed": [RED]},
        ]

        await client.get_existing_trackers("Album", TARGETS)

        assert await client.get_existing_trackers("Album", TARGETS) == set()
        assert await client.get_torrents_for_monitoring({"a"}) == {}

    async def test_starts_over_on_a_full_update(self) -> None:
        """Should keep nothing from before the client restarted."""
        client = make_client()
        client.client.sync_maindata.side_effect = [
            full_update(),
            {"rid": 1, "full_update": True, "torrents": {}, "trackers": {}},
        ]

        await client.get_existing_trackers("Album", TARGETS)

        assert await client.get_existing_trackers("Album", TARGETS) == set()

    async def test_keeps_a_state_that_did_not_change(self) -> None:
        """Should not read a field that an answer leaves out as unknown."""
        client = make_client()
        client.client.sync_maindata.side_effect = [
            full_update(),
            {"rid": 2, "torrents": {"a": {"upspeed": 10}}},
        ]

        await client.get_torrents_for_monitoring({"a"})

        states = await client.get_torrents_for_monitoring({"a"})
        assert states == {"a": TorrentState.SEEDING}

    async def test_uses_the_last_snapshot_when_the_client_is_away(self) -> None:
        """Should answer from what is known, and keep the rid for later."""
        client = make_client()
        client.client.sync_maindata.side_effect = [
            full_update(),
            qbittorrentapi.APIConnectionError("away"),
        ]

        await client.get_existing_trackers("Album", TARGETS)

        assert await client.get_existing_trackers("Album", TARGETS) == {"flacsfor.me"}
        assert client._snapshot.rid == 1


class TestAddTorrent:
    """Tests for what QBittorrentClient sends when it adds a torrent."""

    @pytest.mark.parametrize(("auto_tmm", "expected"), [(False, False), (True, None)])
    async def test_stays_out_of_the_incomplete_folder(
        self, auto_tmm: bool, expected: bool | None
    ) -> None:
        """Should keep a match at save_path, and let auto TMM decide for itself."""
        client = make_client()
        client.downloader_config = MagicMock(use_unified_labels=True, label="n")
        client.client.torrents_add.return_value = "Ok."
        client._get_local_torrent_info = AsyncMock(return_value=("", auto_tmm))
        client._calculate_category_and_tags = MagicMock(return_value=("n", None))
        client.downloader_config.duplicate_categories = False

        with (
            patch("nemorosa.clients.qbittorrent.config") as mock_config,
            patch("nemorosa.clients.qbittorrent.Torrent"),
        ):
            mock_config.cfg.linking.enable_linking = False
            await client._add_torrent(b"", "/music", False, "local")

        sent = client.client.torrents_add.call_args.kwargs
        assert sent["use_download_path"] is expected


class TestProcessRenameMap:
    """Tests for the renames that QBittorrentClient asks for."""

    @pytest.mark.parametrize(
        ("held", "torrent_paths", "rename_map", "expected"),
        [
            pytest.param(
                ["Album/01.flac"],
                ["01.flac"],
                {"01.flac": "1.flac"},
                {"Album/01.flac": "Album/1.flac"},
                id="other file name",
            ),
            pytest.param(
                ["Album/01 x.flac"],
                ["01 \u200ex.flac"],
                {"01 \u200ex.flac": "01 x.flac"},
                {},
                id="character dropped by the client",
            ),
            pytest.param(
                ["Album/01 x.flac"],
                ["01 \u200ex.flac"],
                {"01 \u200ex.flac": "1.flac"},
                {"Album/01 x.flac": "Album/1.flac"},
                id="character dropped and another name",
            ),
            pytest.param(
                ["Theirs/CD1/01.flac", "Theirs/a.jpg"],
                ["CD1/01.flac", "\u200ea.jpg"],
                {},
                {
                    "Theirs/CD1/01.flac": "Album/CD1/01.flac",
                    "Theirs/a.jpg": "Album/a.jpg",
                },
                id="folder rename refused",
            ),
            pytest.param(
                ["CD1/01.flac"],
                ["CD1/01.flac"],
                {},
                {"CD1/01.flac": "Album/CD1/01.flac"},
                id="client leaves out the root folder",
            ),
            pytest.param(
                ["Album/01.flac"],
                ["01.flac"],
                {"01.flac": "../Folder/01.flac"},
                {"Album/01.flac": "Folder/01.flac"},
                id="local folder is not called like the local torrent",
            ),
            pytest.param(
                ["song.flac"],
                [""],
                {"": "01.flac"},
                {"song.flac": "Album/01.flac"},
                id="single file onto one in a folder",
            ),
            pytest.param(
                ["song.flac"],
                [""],
                {"": "."},
                {"song.flac": "Album"},
                id="single files",
            ),
            pytest.param(["song.flac"], [""], {}, {}, id="single file without a match"),
            pytest.param(
                ["Album/01.flac"],
                ["01.flac", ".pad/10"],
                {"01.flac": "1.flac"},
                {"Album/01.flac": "Album/1.flac"},
                id="padding files left out",
            ),
        ],
    )
    async def test_starts_from_the_names_the_client_has(
        self,
        held: list[str],
        torrent_paths: list[str],
        rename_map: dict[str, str],
        expected: dict[str, str],
    ) -> None:
        """Should never ask for a file by a name that the client does not know."""
        client = make_client()
        client.client.torrents_files.return_value = [
            SimpleNamespace(name=name) for name in held
        ]

        renames = await client._process_rename_map(
            "hash", "Album", rename_map, torrent_paths
        )

        assert renames == expected

    async def test_refuses_a_folder_over_a_file(self) -> None:
        """Should not add it at all, because the check would never end."""
        client = make_client()
        client._add_torrent = AsyncMock()
        torrent = MagicMock(files=[PurePath("Album/01.flac")])
        torrent.name = "Album"

        with patch("nemorosa.clients.client_common.config") as mock_config:
            mock_config.cfg.linking.enable_linking = False
            result = await client.inject_torrent(
                torrent, "/music", "song.flac", {"01.flac": "."}, False
            )

        assert result == (False, False)
        client._add_torrent.assert_not_awaited()

    async def test_rechecks_what_an_earlier_attempt_renamed(self) -> None:
        """Should not skip the check when a retry finds nothing left to rename."""
        client = make_client()
        client.client.torrents_files.side_effect = [
            [SimpleNamespace(name="Album/01.flac")],
            [SimpleNamespace(name="Album/1.flac")],
        ]
        client.client.torrents_recheck.side_effect = [conflict(), None]

        with (
            patch("nemorosa.clients.client_common.config") as mock_config,
            patch("anyio.sleep", AsyncMock()),
            patch("asyncio.sleep", AsyncMock()),
        ):
            mock_config.cfg.linking.enable_linking = False
            checked = await client._perform_torrent_rename_and_verify(
                torrent_hash="hash",
                current_name="Album",
                local_torrent_name="Album",
                rename_map={"01.flac": "1.flac"},
                torrent_paths=["01.flac"],
                name_differs=False,
                hash_match=True,
            )

        assert checked is True
        client.client.torrents_rename_file.assert_called_once()
        assert client.client.torrents_recheck.call_count == 2
