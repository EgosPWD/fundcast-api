"""The teacher demo script: dataset split and multipart upload body."""

import csv
import importlib.util
from email.parser import BytesParser
from email.policy import HTTP
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "teacher_demo.py"
spec = importlib.util.spec_from_file_location("teacher_demo", SCRIPT)
assert spec and spec.loader
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


HEADER = ["round_id", "announced_date", "year", "company_domain", "founded_year",
          "investor_count", "company_name"]


def write_csv(path: Path, n_rows: int) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        writer.writerows([[f"r{i}", "2024-05-01", "2024", f"c{i}.io", "2020", "2",
                           f"Acme, {i}"] for i in range(n_rows)])


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_prepare_splits_in_file_order_60_30_10_and_adds_duplicates_and_invalid_rows(
        tmp_path):
    source = tmp_path / "original.csv"
    write_csv(source, 1_000)

    paths = demo.prepare(source, tmp_path / "demo")

    loads = [read_rows(paths[f"carga_{n}"]) for n in (1, 2, 3)]
    own = [[r["round_id"] for r in load if r["round_id"].startswith("r")] for load in loads]
    assert own[0] == [f"r{i}" for i in range(600)]
    assert own[1] == [f"r{i}" for i in range(600, 900)] + [f"r{i}" for i in range(30)]
    assert own[2] == [f"r{i}" for i in range(900, 1_000)] + [f"r{i}" for i in range(10)]
    invalid = [[r for r in load if r["round_id"].startswith("invalid-")] for load in loads]
    assert [len(rows) for rows in invalid] == [0, 50, 10]
    assert {r["round_id"] for r in invalid[1]} == {f"invalid-2-{n}" for n in range(50)}


def test_each_broken_row_breaks_exactly_one_rule(tmp_path):
    source = tmp_path / "original.csv"
    write_csv(source, 1_000)

    broken = [r for r in read_rows(demo.prepare(source, tmp_path / "demo")["carga_2"])
              if r["round_id"].startswith("invalid-")][:4]

    assert broken[0]["announced_date"] == "not-a-date"
    assert broken[1]["investor_count"] == "many"
    assert broken[2]["company_domain"] == ""
    assert int(broken[3]["founded_year"]) == int(broken[3]["year"]) + 1


def test_prepare_accepts_years_written_as_integral_decimals(tmp_path):
    source = tmp_path / "original.csv"
    with source.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        writer.writerows([[f"r{i}", "2024-05-01", "2024.0", f"c{i}.io", "2020.0", "2",
                           f"Acme, {i}"] for i in range(1_000)])

    paths = demo.prepare(source, tmp_path / "demo")

    broken = [r for r in read_rows(paths["carga_2"]) if r["round_id"].startswith("invalid-")]
    assert broken[3]["founded_year"] == "2025"


def test_multipart_body_carries_the_file_bytes_unchanged():
    content = b"round_id,company_name\r\nr1,\"Acme, Inc\"\n"

    body, content_type = demo.multipart_file("file", "carga_1.csv", content)

    message = BytesParser(policy=HTTP).parsebytes(
        f"Content-Type: {content_type}\r\n\r\n".encode() + body)
    (part,) = message.iter_parts()
    assert part.get_param("name", header="content-disposition") == "file"
    assert part.get_filename() == "carga_1.csv"
    assert part.get_payload(decode=True) == content


def test_read_dotenv_decodes_values_like_compose(tmp_path):
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "# comment\n"
        "ADMIN_EMAIL=admin@example.com\n"
        "ADMIN_PASSWORD='demo # secret'\n"
        'DB_PASSWORD="p=ss"\n'
        "export API_PORT=8001 # inline comment\n"
        "EMPTY=\n",
        encoding="utf-8",
    )

    assert demo.read_dotenv(dotenv) == {
        "ADMIN_EMAIL": "admin@example.com", "ADMIN_PASSWORD": "demo # secret",
        "DB_PASSWORD": "p=ss", "API_PORT": "8001", "EMPTY": "",
    }
