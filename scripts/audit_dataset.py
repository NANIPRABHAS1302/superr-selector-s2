"""CLI entrypoint for Phase 1 SupeRR Selector Season 2 data-quality audit."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.superr_selector.data_audit import DEFAULT_CHUNK_SIZE, run_full_audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Phase 1 data inventory, schema audit, and quality checks."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Path to raw CSV directory (default: data/raw).",
    )
    parser.add_argument(
        "--audit-out-dir",
        type=Path,
        default=Path("outputs/audit"),
        help="Path for audit JSON/CSV outputs (default: outputs/audit).",
    )
    parser.add_argument(
        "--docs-out-dir",
        type=Path,
        default=Path("docs/data_audit"),
        help="Path for audit Markdown reports (default: docs/data_audit).",
    )
    parser.add_argument(
        "--outputs-dir",
        type=Path,
        default=Path("outputs"),
        help="Path to existing outputs directory for provenance checks (default: outputs).",
    )
    parser.add_argument(
        "--data-pack-dir",
        type=Path,
        default=Path("Data Pack"),
        help="Path to Data Pack directory for parity check (default: Data Pack).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Chunk size for streaming ball_by_ball.csv (default: {DEFAULT_CHUNK_SIZE}).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = run_full_audit(
        raw_dir=args.raw_dir,
        audit_out_dir=args.audit_out_dir,
        docs_out_dir=args.docs_out_dir,
        outputs_dir=args.outputs_dir,
        data_pack_dir=args.data_pack_dir,
        chunk_size=args.chunk_size,
    )

    checks = result["checks"]
    counts = Counter(c["status"] for c in checks)
    print("=" * 80)
    print("SUPERR SELECTOR S2 — PHASE 1 DATA QUALITY AUDIT SUMMARY")
    print("=" * 80)
    for chk in checks:
        print(
            f"[{chk['status']:10s}] {chk['check_id']} | {chk['check_name']} "
            f"(discrepancies={chk['discrepancy_count']})"
        )
    print("-" * 80)
    print(
        f"Totals: VERIFIED={counts.get('VERIFIED', 0)}, "
        f"WARNING={counts.get('WARNING', 0)}, "
        f"FAILED={counts.get('FAILED', 0)}, "
        f"NOT TESTED={counts.get('NOT TESTED', 0)}"
    )
    print("Generated artifacts:")
    for key, path_str in result["artifacts"].items():
        print(f"  - {key}: {path_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
