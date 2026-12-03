import csv
import json
from hashlib import sha256
from pathlib import Path

import pytest

from hybrid_scam_detection.data.partitioning.grouping import study_groups
from hybrid_scam_detection.data.partitioning.similarity import JaccardIndex
from hybrid_scam_detection.data.prepare import main as prepare
from hybrid_scam_detection.data.prepared_reader import read_prepared_dataset
from hybrid_scam_detection.data.reader import DatasetReadError
from hybrid_scam_detection.data.research_groups import main as research

REVISION = "1" * 40
PRESERVED = "  Synthetic, line one\r\nline two\nline three.  "
BRIDGE = "zzzz zxyy wxvu"


def write_csv(path: Path, rows: list[list[str]]) -> None:
    """Записывает синтетические записи без изменения переносов."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)


@pytest.fixture
def prepared_manifest(tmp_path: Path) -> Path:
    """Готовит снимок с межклассовой цепочкой и связью через повтор."""
    raw = tmp_path / "raw"
    non_scam = "Non-scam/Employment.csv"
    scam = "Scam/Lottery.csv"
    write_csv(
        raw / non_scam,
        [
            ["description", "category", "rewrite_description"],
            ["abcdefghijklmn", "employment", ""],
            [" ABCDEFGHIJKLMN ", "employment", BRIDGE],
            [PRESERVED, "employment", ""],
            ["NA", "employment", ""],
        ],
    )
    write_csv(
        raw / scam,
        [
            ["description", "category", "rewrite_description"],
            ["abcdefghijklmnopq", "lottery", ""],
            ["abcdefghijklmnopqrst", "lottery", ""],
            [BRIDGE, "lottery", ""],
            ["Completely separate synthetic paragraph", "lottery", BRIDGE],
        ],
    )
    source = raw / "manifest.json"
    source.write_text(
        json.dumps(
            {
                "dataset_id": "Shouninger/ScamBench",
                "revision": REVISION,
                "files": [non_scam, scam],
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "processed"
    assert (
        prepare(
            [
                "--manifest",
                str(source),
                "--output-dir",
                str(output),
                "--report-dir",
                str(tmp_path / "preparation"),
            ]
        )
        == 0
    )
    return output / REVISION / "manifest.json"


def test_exact_jaccard_and_inclusive_boundary() -> None:
    texts = ["abcdefghijk", "abcdefghijklmn", "zzzzz", " ABCDEFGHIJK ", "NA", ""]
    index = JaccardIndex(texts, block_size=2)
    boundary, distinct, identical, short = list(
        index.score_pairs([(0, 1), (0, 2), (0, 3), (4, 5)])
    )

    assert (boundary.intersection, boundary.union, boundary.score) == (7, 10, 0.7)
    assert boundary.at_least(70) and not boundary.at_least(71)
    assert distinct.score == 0 and identical.score == 1 and short.score == 0
    assert index.empty_rows == 2
    pairs = list(index.find_pairs(["a", "b", "c", "d", "e", "f"], 70))
    assert {(pair.left, pair.right) for pair in pairs} == {(0, 1), (0, 3), (1, 3)}

    empty = JaccardIndex(["", "short"[:4]])
    assert list(empty.find_pairs(["a", "b"], 70)) == []
    assert next(empty.score_pairs([(0, 1)])).score == 0


def test_prepared_reader_preserves_text_and_rejects_bad_checksum(
    prepared_manifest: Path,
) -> None:
    data = read_prepared_dataset(prepared_manifest)

    assert {PRESERVED, "NA"} <= {row["text"] for row in data.messages.values()}
    assert {row["target"] for row in data.messages.values()} == {"0", "1"}
    file = prepared_manifest.with_name("messages.csv")
    file.write_bytes(file.read_bytes() + b"\r\n")

    with pytest.raises(DatasetReadError, match="Контрольная сумма"):
        read_prepared_dataset(prepared_manifest)


@pytest.mark.parametrize(
    ("name", "column", "value", "expected"),
    [
        ("rewrites.csv", "canonical_message_id", "f" * 64, "связь переформулировки"),
        ("source_mapping.csv", "target", "7", "класс или происхождение"),
        ("messages.csv", "message_id", None, "повторный ID"),
    ],
)
def test_prepared_reader_validates_rows_even_with_matching_hash(
    prepared_manifest: Path, name: str, column: str, value: str | None, expected: str
) -> None:
    table = prepared_manifest.with_name(name)
    with table.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        assert reader.fieldnames
        header = reader.fieldnames

    rows[0][column] = value if value is not None else rows[1][column]
    write_csv(table, [header, *[[row[field] for field in header] for row in rows]])
    metadata = json.loads(prepared_manifest.read_text(encoding="utf-8"))
    metadata["table_sha256"][name] = sha256(table.read_bytes()).hexdigest()
    prepared_manifest.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(DatasetReadError, match=expected):
        read_prepared_dataset(prepared_manifest)


def test_transitivity_mixed_classes_and_alias_rewrite_bridge(
    prepared_manifest: Path,
) -> None:
    data = read_prepared_dataset(prepared_manifest)
    result = study_groups(data, block_size=1)

    assert result == study_groups(data, block_size=4)
    low = result.summary["thresholds"][0]
    high = result.summary["thresholds"][-1]

    assert low["originals_only"]["largest_group"] == 3
    assert low["largest_group"] == 5
    assert low["mixed_target_groups"] == 1
    assert low["chaining"]["pairs_without_direct_edge"] > 0
    assert low["chaining"]["largest_component"]["minimum_canonical_jaccard"] == 0
    assert high["largest_group"] == 3
    assert high["originals_only"]["largest_group"] == 1
    assert high["edges_added_by_rewrites"] == 3
    assert high["pairs_by_type"]["rewrite_rewrite"] == 1
    assert high["pairs_by_type"]["original_rewrite"] == 2
    assert result.summary["known_original_rewrite"]["total"] == 2
    assert low["known_original_rewrite_at_threshold"] == 0

    owner = next(
        key for key, row in data.messages.items() if row["text"] == "abcdefghijklmn"
    )
    known_alias = [
        (result.documents[pair.left], result.documents[pair.right])
        for pair in result.known_pairs
        if result.documents[pair.left].canonical_id == owner
    ]
    assert len(known_alias) == 1
    original, rewrite = known_alias[0]
    assert original.identifier != owner and rewrite.original_id == original.identifier
    assert rewrite.canonical_id == owner


def test_cli_reproducible_and_keeps_private_ids_out_of_reports(
    prepared_manifest: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    inputs = {
        path.name: path.read_bytes() for path in prepared_manifest.parent.iterdir()
    }
    args = ["--manifest", str(prepared_manifest)]

    assert research([*args, "--details-dir", "outside"]) == 1
    assert research([*args, "--report-dir", str(prepared_manifest.parent)]) == 1
    assert research(args) == 0
    assert (
        research(
            [
                *args,
                "--report-dir",
                "repeat",
                "--details-dir",
                "data/repeat",
                "--block-size",
                "1",
            ]
        )
        == 0
    )

    for left, right in (
        ("reports/grouping", "repeat"),
        (f"data/grouping/{REVISION}", f"data/repeat/{REVISION}"),
    ):
        files = sorted(Path(left).iterdir())
        assert files and all(
            path.read_bytes() == (Path(right) / path.name).read_bytes()
            for path in files
        )

    aggregate = Path("reports/grouping/summary.json").read_text(encoding="utf-8")
    assert PRESERVED not in aggregate
    assert all(
        message_id not in aggregate
        for message_id in read_prepared_dataset(prepared_manifest).messages
    )
    assert inputs == {
        path.name: path.read_bytes() for path in prepared_manifest.parent.iterdir()
    }
