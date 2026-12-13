"""Detect whether the IEEE-CIS files are present and well-formed, without fabricating anything.

FraudLens never downloads or synthesizes the dataset. If files are missing, every
consumer (pipeline, API, dashboard) reports a ``setup_required`` state that points to
docs/dataset.md.

CLI:  python -m fraud_detection.data.acquisition
"""

from __future__ import annotations

import csv
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from fraud_detection.data import schema

ACQUISITION_GUIDE = "docs/dataset.md"

# file key -> (filename, expected header, required for training?)
EXPECTED_FILES: dict[str, tuple[str, list[str], bool]] = {
    "train_transaction": ("train_transaction.csv", schema.TRAIN_TRANSACTION_COLS, True),
    "train_identity": ("train_identity.csv", schema.IDENTITY_COLS, True),
    "test_transaction": ("test_transaction.csv", schema.TEST_TRANSACTION_COLS, False),
    "test_identity": ("test_identity.csv", schema.IDENTITY_COLS, False),
    "sample_submission": ("sample_submission.csv", [schema.ID_COL, schema.TARGET_COL], False),
}


@dataclass
class FileStatus:
    key: str
    filename: str
    present: bool
    required_for_training: bool
    size_bytes: int | None = None
    header_ok: bool | None = None
    missing_columns: list[str] = field(default_factory=list)
    unexpected_columns: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class DataStatus:
    raw_dir: str
    files: list[FileStatus]

    @property
    def ready_for_training(self) -> bool:
        return all(f.present and f.header_ok for f in self.files if f.required_for_training)

    @property
    def state(self) -> str:
        return "ready" if self.ready_for_training else "setup_required"

    def to_dict(self) -> dict:
        return {
            "state": self.state,
            "raw_dir": self.raw_dir,
            "guide": ACQUISITION_GUIDE,
            "files": [asdict(f) for f in self.files],
        }


def read_header(path: Path) -> list[str]:
    with open(path, newline="", encoding="utf-8") as fh:
        row = next(csv.reader(fh), None)
    if row is None:
        raise ValueError("file is empty")
    return row


def check_raw_data(raw_dir: Path) -> DataStatus:
    statuses: list[FileStatus] = []
    for key, (filename, expected, required) in EXPECTED_FILES.items():
        path = raw_dir / filename
        st = FileStatus(key=key, filename=filename, present=path.is_file(), required_for_training=required)
        if st.present:
            st.size_bytes = path.stat().st_size
            try:
                header = read_header(path)
                if "identity" in key:
                    header = schema.normalize_identity_columns(header)
                st.missing_columns = [c for c in expected if c not in header]
                st.unexpected_columns = [c for c in header if c not in expected]
                st.header_ok = not st.missing_columns
            except (OSError, ValueError, UnicodeDecodeError) as exc:
                st.header_ok = False
                st.error = f"{type(exc).__name__}: {exc}"
        statuses.append(st)
    return DataStatus(raw_dir=str(raw_dir), files=statuses)


def _format_report(status: DataStatus) -> str:
    lines = [f"IEEE-CIS raw data in {status.raw_dir}", ""]
    for f in status.files:
        if not f.present:
            mark = "MISSING"
        elif f.header_ok:
            mark = f"ok ({f.size_bytes / 1e6:,.1f} MB)"
        else:
            mark = "INVALID"
        req = "required" if f.required_for_training else "optional"
        lines.append(f"  {f.filename:<24} {req:<9} {mark}")
        if f.error:
            lines.append(f"      error: {f.error}")
        if f.missing_columns:
            shown = ", ".join(f.missing_columns[:8])
            more = f" (+{len(f.missing_columns) - 8} more)" if len(f.missing_columns) > 8 else ""
            lines.append(f"      missing columns: {shown}{more}")
    lines.append("")
    if status.ready_for_training:
        lines.append("State: READY — required training files are present and well-formed.")
    else:
        lines.append(f"State: SETUP REQUIRED — see {ACQUISITION_GUIDE} to obtain the data.")
    return "\n".join(lines)


def main() -> int:
    from fraud_detection.config import get_settings

    status = check_raw_data(get_settings().raw_dir)
    print(_format_report(status))
    return 0 if status.ready_for_training else 1


if __name__ == "__main__":
    sys.exit(main())
