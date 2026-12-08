"""Teacher flow demo for the final exam: empty database -> load 60 % -> train ->
load 30 % -> retrain -> load 10 % -> retrain, against a running API.

    python scripts/teacher_demo.py prepare
    docker compose down -v      # the demo starts from an EMPTY database
    docker compose up -d --build
    python scripts/teacher_demo.py run

`prepare` splits the Kaggle CSV in file order into carga_1 (60 %), carga_2 (30 %) and
carga_3 (10 %). carga_2 and carga_3 also carry copies of carga_1 rows (counted as
duplicates) and broken rows (counted as invalid), so every load shows the three counters.
Loading the three files stores every original row exactly once, in file order: the last
retrain sees the same data as the notebook.

Only the standard library is used, so the script runs with any Python 3.10+.
"""

import argparse
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data" / "global_startup_funding_sample.csv"
DEFAULT_OUT = ROOT / "data" / "demo"
SHARES = (0.6, 0.3)  # carga_3 takes the rest (10 %)
DUPLICATED_ROWS = (0, 30, 10)
INVALID_ROWS = (0, 50, 10)
RETRAIN_TIMEOUT_S = 600


def _break_row(row: list[str], header: list[str], kind: int) -> list[str]:
    """Copy of `row` that the API rejects as invalid, in one of four ways."""
    broken = list(row)
    column = header.index
    if kind == 0:
        broken[column("announced_date")] = "not-a-date"
    elif kind == 1:
        broken[column("investor_count")] = "many"
    elif kind == 2:
        broken[column("company_domain")] = ""
    else:  # founded after the round: negative company age
        # int(float(...)) also reads integral decimals such as "2024.0".
        broken[column("founded_year")] = str(int(float(broken[column("year")])) + 1)
    return broken


def prepare(source: Path, out_dir: Path) -> dict[str, Path]:
    """Split `source` in file order into carga_1 (60 %), carga_2 (30 %) and carga_3 (rest);
    carga_2 and carga_3 get DUPLICATED_ROWS copies of carga_1 rows and INVALID_ROWS broken
    rows (round_id `invalid-<load>-<n>`), appended after their own rows."""
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = list(reader)
    first_end = round(len(rows) * SHARES[0])
    second_end = first_end + round(len(rows) * SHARES[1])
    parts = [rows[:first_end], rows[first_end:second_end], rows[second_end:]]
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for number, part in enumerate(parts, start=1):
        extra = list(parts[0][:DUPLICATED_ROWS[number - 1]])
        for n in range(INVALID_ROWS[number - 1]):
            broken = _break_row(part[n % len(part)], header, n % 4)
            if "round_id" in header:
                broken[header.index("round_id")] = f"invalid-{number}-{n}"
            extra.append(broken)
        name = f"carga_{number}"
        paths[name] = out_dir / f"{name}.csv"
        with paths[name].open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(part + extra)
    return paths


def multipart_file(field: str, filename: str, content: bytes) -> tuple[bytes, str]:
    """Encode one file as multipart/form-data; returns the body and its Content-Type."""
    boundary = uuid.uuid4().hex
    head = (f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
            "Content-Type: text/csv\r\n\r\n").encode()
    return head + content + f"\r\n--{boundary}--\r\n".encode(), \
        f"multipart/form-data; boundary={boundary}"


class Api:
    def __init__(self, base_url: str) -> None:
        self._base, self._token = base_url.rstrip("/"), None

    def call(self, method: str, path: str, body: bytes | None = None,
             content_type: str = "application/json", timeout: float = 30) -> dict:
        request = urllib.request.Request(self._base + path, data=body, method=method)
        if body is not None:
            request.add_header("Content-Type", content_type)
        if self._token:
            request.add_header("Authorization", f"Bearer {self._token}")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            sys.exit(f"{method} {path} -> {exc.code}: {detail}")

    def wait_healthy(self, attempts: int = 60) -> None:
        for _ in range(attempts):
            try:
                with urllib.request.urlopen(self._base + "/health", timeout=5):
                    return
            except OSError:
                time.sleep(2)
        sys.exit(f"the API at {self._base} did not answer /health")

    def login(self, email: str, password: str) -> None:
        body = json.dumps({"email": email, "password": password}).encode()
        self._token = self.call("POST", "/auth/login", body)["access_token"]


def read_dotenv(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if "=" not in line or line.startswith("#"):
            continue
        key, _, value = line.removeprefix("export ").partition("=")
        values[key.strip()] = _dotenv_value(value.strip())
    return values


def _dotenv_value(raw: str) -> str:
    """Decode a value the way Compose and pydantic-settings do: enclosing quotes are
    removed (and keep a `#` inside them); an unquoted value ends at ` #`."""
    if len(raw) >= 2 and raw[0] in "'\"" and raw[-1] == raw[0]:
        return raw[1:-1]
    return raw.split(" #", 1)[0].rstrip()


def show_version(label: str, version: dict) -> None:
    m = version["metrics"]
    state = "ACTIVE" if version.get("is_active", version.get("activated")) else "inactive"
    print(f"  {label}: v{version['version']} {state}  R2={m['r2']:.4f}  "
          f"MAE_log={m['mae_log']:.4f}  n_train={version['n_train']}  n_test={version['n_test']}")


def run(api: Api, loads: list[Path]) -> None:
    api.wait_healthy()
    active = api.call("GET", "/metrics")["active"]
    print("Start")
    if active is None:
        print("  no model yet: the first training happens after the first load")
    else:
        show_version("active model", active)
    for step, load in enumerate(loads, start=1):
        print(f"\nStep {step}: upload {load.name}")
        body, content_type = multipart_file("file", load.name, load.read_bytes())
        loaded = api.call("POST", "/training-files", body, content_type, timeout=120)
        print(f"  sent={loaded['rows']} loaded={loaded['rows_inserted']} "
              f"duplicated={loaded['rows_duplicated']} invalid={loaded['rows_rejected']}")
        print(f"Step {step}: train on every row of funding_rounds (new 80/20 split)")
        outcome = api.call("POST", "/retrain", b"", timeout=RETRAIN_TIMEOUT_S)
        show_version("new model", outcome)
        if outcome["message"]:
            print(f"  {outcome['message']}")
    print("\nVersion history (GET /metrics)")
    for version in api.call("GET", "/metrics")["versions"]:
        show_version("version", version)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="split the Kaggle CSV into 3 loads: 60/30/10")
    prep.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    prep.add_argument("--out", type=Path, default=DEFAULT_OUT)
    go = commands.add_parser("run", help="upload -> train, three times, from an empty DB")
    go.add_argument("--url", default="http://localhost:8000")
    go.add_argument("--loads", type=Path, nargs="+",
                    default=[DEFAULT_OUT / f"carga_{n}.csv" for n in (1, 2, 3)])
    args = parser.parse_args()

    if args.command == "prepare":
        for name, path in prepare(args.source, args.out).items():
            with path.open(newline="", encoding="utf-8") as handle:
                # csv rows, not lines: a quoted field may contain a line break.
                print(f"{name}: {sum(1 for _ in csv.reader(handle)) - 1} rows -> {path}")
        return
    env = {**read_dotenv(ROOT / ".env"), **os.environ}
    if not env.get("ADMIN_EMAIL") or not env.get("ADMIN_PASSWORD"):
        sys.exit("set ADMIN_EMAIL and ADMIN_PASSWORD (environment or .env)")
    api = Api(args.url)
    api.wait_healthy()
    api.login(env["ADMIN_EMAIL"], env["ADMIN_PASSWORD"])
    run(api, args.loads)


if __name__ == "__main__":
    main()
