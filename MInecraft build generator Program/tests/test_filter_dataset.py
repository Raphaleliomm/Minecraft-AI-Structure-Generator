import sys

import pytest

import filter_dataset as filters


def test_dry_run_does_not_create_output_or_move_similar_names(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    target = tmp_path / "target"
    for name in ("house[2].schem", "house[2].txt", "house2.txt", "house[2].v2.txt"):
        (source / name).write_text("data")
    moved = filters.move_family(source / "house[2].schem", source, target, True)
    assert sorted(p.name for p in moved) == ["house[2].schem", "house[2].txt"]
    assert not target.exists()
    assert len(list(source.iterdir())) == 4


def test_existing_destination_rejects_entire_family(tmp_path):
    target = tmp_path / "out"
    target.mkdir()
    (target / "a.txt").write_text("keep")
    (tmp_path / "a.txt").write_text("source")
    path = tmp_path / "a.schem"
    path.touch()
    with pytest.raises(FileExistsError):
        filters.move_family(path, tmp_path, target, False)
    assert path.exists()
    assert (target / "a.txt").read_text() == "keep"


def test_missing_source_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["filter_dataset.py", "--source-dir", str(tmp_path / "missing")])
    with pytest.raises(SystemExit) as exc:
        filters.main()
    assert exc.value.code == 2
