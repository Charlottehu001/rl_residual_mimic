"""Readiness checks only: never load target annotations or unlicensed hand models."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
from datetime import datetime, timezone


def main():
    parser = argparse.ArgumentParser(description='Check HaMeR prerequisites; does not run mesh prediction.')
    parser.add_argument('--mano', type=Path, help='Path to user-licensed MANO_RIGHT.pkl; only checks file presence')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    archive = root / 'tools/hamer/hamer_demo_data.tar.gz'
    expected = 6037554929  # Official HTTP Content-Length checked on 2026-09-17.
    archive_size = archive.stat().st_size if archive.exists() else 0
    checks = {'archive_size_matches': archive_size == expected,
              'mano_file_present': bool(args.mano and args.mano.is_file() and args.mano.stat().st_size > 0)}
    try:
        from hamer.models import HAMER  # noqa: F401
        checks['core_import'] = True
        error = None
    except Exception as exc:
        checks['core_import'] = False
        error = f'{type(exc).__name__}: {exc}'
    report = {
        'checked_at_utc': datetime.now(timezone.utc).isoformat(),
        'checks': checks, 'import_error': error,
        'archive_bytes': archive_size, 'archive_expected_bytes': expected,
        'archive_integrity_verified': False,
        'mano_path': str(args.mano.resolve()) if args.mano else None,
        'license_status': 'User must supply legally obtained template; presence does not prove license.',
        'mesh_inference_run': False,
        'status': 'prerequisites_present_but_full_loading_untested' if all(checks.values()) else 'blocked',
        'next_step': 'Verify archive, prepare prediction entry, and run one fixed RGB frame only after licensed MANO is available.',
        'code_commit': subprocess.check_output(['git', '-C', str(root/'tools/hamer'), 'rev-parse', 'HEAD'], text=True).strip(),
        'packages': {p: importlib.metadata.version(p) for p in ['torch', 'torchvision', 'numpy', 'pytorch-lightning', 'smplx', 'timm']},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if all(checks.values()) else 2


if __name__ == '__main__':
    raise SystemExit(main())
