import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from httpx2 import ConnectError, Request, Response
from huggingface_hub import DatasetInfo
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
    LocalTokenNotFoundError,
    OfflineModeIsEnabled,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from hybrid_scam_detection.common.file_io import sha256_file
from hybrid_scam_detection.data import download
from hybrid_scam_detection.data.reader import DatasetReadError, read_dataset

COMMIT = "48c8cb284a7f454644f4006103587da13c05a2ed"
OTHER_COMMIT = "2" * 40
CSV_FILES = ("Non-scam/example.csv", "Scam/nested/example.csv", "Scam/another.csv")


def dataset_info(commit: str, filenames: tuple[str, ...] = CSV_FILES) -> DatasetInfo:
    """Создаёт метаданные синтетической ревизии."""
    return DatasetInfo(
        id="Shouninger/ScamBench",
        sha=commit,
        siblings=[{"rfilename": name} for name in filenames],
    )


def create_snapshot(
    directory: Path, filenames: tuple[str, ...] = CSV_FILES, contents: str = "text\n"
) -> Path:
    """Создаёт синтетический снимок в тестовой директории."""
    for name in filenames:
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")

    return directory


def http_error(error_type: type[HfHubHTTPError], status: int) -> HfHubHTTPError:
    """Создаёт синтетическую ошибку HTTP без сетевого запроса."""
    response = Response(status, request=Request("GET", "https://example.invalid"))
    return error_type("private detail", response=response)


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock]:
    """Подменяет оба вызова Hub и блокирует сетевой доступ из загрузчика."""
    info = Mock(return_value=dataset_info(COMMIT))
    snapshot = Mock(side_effect=AssertionError("Неожиданный вызов snapshot_download"))
    monkeypatch.setattr(download, "HfApi", Mock(return_value=Mock(dataset_info=info)))
    monkeypatch.setattr(download, "snapshot_download", snapshot)
    return info, snapshot


def test_download_pins_revision_and_preserves_csv_paths(
    hub: tuple[Mock, Mock], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    info, snapshot = hub
    extras = ("README.md", "Other/example.csv", "Scam/notes.txt")
    info.return_value = dataset_info(COMMIT, CSV_FILES + extras)
    cached = create_snapshot(tmp_path / "cache", CSV_FILES + extras)
    snapshot.side_effect = None
    snapshot.return_value = str(cached)
    monkeypatch.chdir(tmp_path)

    manifest = download.download_dataset(Path("custom output"), "release-v1")

    info.assert_called_once_with(
        "Shouninger/ScamBench",
        revision="release-v1",
        expand=["sha", "siblings"],
        token=True,
    )
    snapshot.assert_called_once_with(
        "Shouninger/ScamBench",
        repo_type="dataset",
        revision=COMMIT,
        allow_patterns=["Scam/*.csv", "Non-scam/*.csv"],
        token=True,
    )

    assert manifest == tmp_path / "custom output" / COMMIT / "manifest.json"
    assert json.loads(manifest.read_text(encoding="utf-8")) == {
        "dataset_id": "Shouninger/ScamBench",
        "revision": COMMIT,
        "files": sorted(CSV_FILES),
        "format_version": 2,
        "csv_sha256": {name: sha256_file(cached / name) for name in CSV_FILES},
    }
    assert sorted(
        path.relative_to(manifest.parent).as_posix()
        for path in manifest.parent.rglob("*")
        if path.is_file()
    ) == sorted((*CSV_FILES, "manifest.json"))

    for name in CSV_FILES:
        assert (manifest.parent / name).read_bytes() == (cached / name).read_bytes()


def test_repeat_run_reuses_completed_revision(
    hub: tuple[Mock, Mock], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    info, snapshot = hub
    snapshot.side_effect = None
    snapshot.return_value = str(create_snapshot(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)

    first = download.download_dataset()
    second = download.download_dataset()

    assert first == second == tmp_path / "data" / "raw" / COMMIT / "manifest.json"
    assert info.call_count == 2
    assert info.call_args.kwargs["revision"] == COMMIT
    snapshot.assert_called_once()


@pytest.mark.parametrize(
    "checksums", [None, {}, {name: "z" * 64 for name in CSV_FILES}]
)
def test_versioned_manifest_requires_valid_checksums(
    checksums: dict[str, str] | None, tmp_path: Path
) -> None:
    manifest = tmp_path / "manifest.json"
    payload = {
        "dataset_id": "Shouninger/ScamBench",
        "revision": COMMIT,
        "files": sorted(CSV_FILES),
        "format_version": 2,
    }
    if checksums is not None:
        payload["csv_sha256"] = checksums
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(DatasetReadError, match="корректные SHA-256"):
        read_dataset(manifest)


def test_raw_reader_and_reuse_reject_tampering(
    hub: tuple[Mock, Mock], tmp_path: Path
) -> None:
    _, snapshot = hub
    snapshot.side_effect = None
    snapshot.return_value = str(
        create_snapshot(tmp_path / "cache", contents="description\nSynthetic message\n")
    )
    output = tmp_path / "raw"
    manifest = download.download_dataset(output)
    assert read_dataset(manifest).integrity_verified
    (manifest.parent / CSV_FILES[0]).write_text(
        "description\nChanged message\n", encoding="utf-8"
    )
    with pytest.raises(DatasetReadError, match="SHA-256 CSV"):
        read_dataset(manifest)
    with pytest.raises(download.DatasetDownloadError, match="SHA-256 CSV"):
        download.download_dataset(output)
    snapshot.assert_called_once()


def test_legacy_manifest_keeps_original_identity(
    hub: tuple[Mock, Mock], tmp_path: Path
) -> None:
    _, snapshot = hub
    output = tmp_path / "raw"
    root = create_snapshot(output / COMMIT, contents="description\nSynthetic message\n")
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset_id": "Shouninger/ScamBench",
                "revision": COMMIT,
                "files": sorted(CSV_FILES),
            }
        ),
        encoding="utf-8",
    )
    original_hash = sha256_file(manifest)
    with pytest.warns(UserWarning, match="Исторический manifest"):
        assert download.download_dataset(output) == manifest
    dataset = read_dataset(manifest)
    assert not dataset.integrity_verified
    assert dataset.manifest_sha256 == sha256_file(manifest) == original_hash
    assert dataset.revision == COMMIT
    snapshot.assert_not_called()


def test_revisions_remain_separate(hub: tuple[Mock, Mock], tmp_path: Path) -> None:
    info, snapshot = hub
    next_files = ("Non-scam/example.csv", "Scam/new.csv")
    info.side_effect = [dataset_info(COMMIT), dataset_info(OTHER_COMMIT, next_files)]
    snapshot.side_effect = [
        str(create_snapshot(tmp_path / "cache1", contents="text\nold\n")),
        str(create_snapshot(tmp_path / "cache2", next_files, "text\nnew\n")),
    ]
    output = tmp_path / "raw"

    first = download.download_dataset(output)
    second = download.download_dataset(output, revision=OTHER_COMMIT)

    assert (first.parent.name, second.parent.name) == (COMMIT, OTHER_COMMIT)
    assert (first.parent / CSV_FILES[0]).read_text(encoding="utf-8") == "text\nold\n"
    assert (second.parent / next_files[0]).read_text(encoding="utf-8") == "text\nnew\n"
    assert not (second.parent / CSV_FILES[1]).exists()


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (LocalTokenNotFoundError("private detail"), "hf auth login"),
        (http_error(GatedRepoError, 403), "Нет доступа"),
        (http_error(RepositoryNotFoundError, 404), "ScamBench недоступен"),
        (http_error(HfHubHTTPError, 401), "отклонил авторизацию"),
        (http_error(HfHubHTTPError, 403), "ScamBench недоступен"),
        (http_error(HfHubHTTPError, 503), "HTTP 503"),
        (http_error(RevisionNotFoundError, 404), "Ревизия ScamBench не найдена"),
        (ConnectError("private detail"), "Проверьте сеть"),
        (OfflineModeIsEnabled("private detail"), "режим офлайн"),
    ],
)
def test_hub_errors_are_clear_and_sanitized(
    hub: tuple[Mock, Mock], tmp_path: Path, error: Exception, message: str
) -> None:
    info, snapshot = hub
    info.side_effect = error

    with pytest.raises(download.DatasetDownloadError, match=message) as raised:
        download.download_dataset(tmp_path / "raw")

    assert "private detail" not in str(raised.value)
    assert not (tmp_path / "raw").exists()
    snapshot.assert_not_called()


@pytest.mark.parametrize(
    ("commit", "filenames", "message"),
    [
        ("../other", CSV_FILES, "полный commit hash"),
        (COMMIT, ("Scam/example.csv", "Other/example.csv"), "Non-scam/"),
        (COMMIT, ("Non-scam/example.csv", "Scam/../example.csv"), "путь к CSV"),
    ],
)
def test_invalid_metadata_is_rejected(
    hub: tuple[Mock, Mock],
    tmp_path: Path,
    commit: str,
    filenames: tuple[str, ...],
    message: str,
) -> None:
    info, snapshot = hub
    info.return_value = dataset_info(commit, filenames)

    with pytest.raises(download.DatasetDownloadError, match=message):
        download.download_dataset(tmp_path / "raw")

    snapshot.assert_not_called()


def test_partial_snapshot_can_be_retried(
    hub: tuple[Mock, Mock], tmp_path: Path
) -> None:
    _, snapshot = hub
    cached = create_snapshot(tmp_path / "cache", CSV_FILES[:2])
    snapshot.side_effect = None
    snapshot.return_value = str(cached)
    output = tmp_path / "raw"

    with pytest.raises(
        download.DatasetDownloadError, match="отсутствуют ожидаемые CSV"
    ):
        download.download_dataset(output)

    assert not (output / COMMIT).exists()
    create_snapshot(cached, CSV_FILES[2:])
    manifest = download.download_dataset(output)
    assert manifest.is_file()


def test_snapshot_error_is_reported(hub: tuple[Mock, Mock], tmp_path: Path) -> None:
    _, snapshot = hub
    snapshot.side_effect = LocalEntryNotFoundError("private detail")

    with pytest.raises(download.DatasetDownloadError, match="Проверьте сеть"):
        download.download_dataset(tmp_path / "raw")

    assert not (tmp_path / "raw").exists()


def test_copy_failure_leaves_no_published_revision(
    hub: tuple[Mock, Mock], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, snapshot = hub
    snapshot.side_effect = None
    snapshot.return_value = str(create_snapshot(tmp_path / "cache"))
    output = tmp_path / "raw"

    with monkeypatch.context() as patch:
        patch.setattr(download, "copyfile", Mock(side_effect=PermissionError()))
        with pytest.raises(
            download.DatasetDownloadError, match="прочитать или сохранить"
        ):
            download.download_dataset(output)

    assert list(output.iterdir()) == []
    assert download.download_dataset(output).is_file()


def test_existing_directory_is_not_overwritten(
    hub: tuple[Mock, Mock], tmp_path: Path
) -> None:
    _, snapshot = hub
    output = tmp_path / "raw"
    revision_dir = create_snapshot(output / COMMIT, CSV_FILES[:1])
    local_file = revision_dir / CSV_FILES[0]

    with pytest.raises(download.DatasetDownloadError, match="Локальный каталог"):
        download.download_dataset(output)

    assert local_file.read_text(encoding="utf-8") == "text\n"
    snapshot.assert_not_called()


def test_cli_forwards_arguments_and_reports_failure(
    hub: tuple[Mock, Mock],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    info, snapshot = hub
    info.return_value = dataset_info(OTHER_COMMIT)
    snapshot.side_effect = None
    snapshot.return_value = str(create_snapshot(tmp_path / "cache"))

    assert (
        download.main(["--output-dir", str(tmp_path / "raw"), "--revision", "v2"]) == 0
    )
    assert info.call_args.kwargs["revision"] == "v2"
    assert (
        str(tmp_path / "raw" / OTHER_COMMIT / "manifest.json")
        in capsys.readouterr().out
    )

    assert download.main(["--revision", ""]) == 1
    result = capsys.readouterr()
    assert "непустое значение --revision" in result.err
    assert not result.out
    assert info.call_count == 1


def test_explicit_commit_must_match_hub(hub: tuple[Mock, Mock], tmp_path: Path) -> None:
    _, snapshot = hub

    with pytest.raises(download.DatasetDownloadError, match="другой commit hash"):
        download.download_dataset(tmp_path / "raw", OTHER_COMMIT)

    snapshot.assert_not_called()
