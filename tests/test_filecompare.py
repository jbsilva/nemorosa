"""Unit tests for comparing the files of two torrents."""

from nemorosa.filecompare import generate_rename_map


def test_a_local_file_is_used_once() -> None:
    """Two files cannot get one name, even when both have the right size."""
    local = {"01.flac": 100, "front.jpg": 5}
    torrent = {"01.flac": 100, "cover.jpg": 5, "folder.jpg": 5}

    assert generate_rename_map(local, torrent) == {"cover.jpg": "front.jpg"}
