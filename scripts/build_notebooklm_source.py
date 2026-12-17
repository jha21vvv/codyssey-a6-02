"""순수 프로덕션 소스 코드(src/*.py)만을 단일 텍스트 파일(NOTEBOOKLM_FULL_SOURCE.txt)로 통합하는 빌더."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
OUT_FILE = PROJECT_ROOT / "NOTEBOOKLM_FULL_SOURCE.txt"

ORDERED_FILES = [
    "__init__.py",
    "config.py",
    "data_loader.py",
    "diagnosis.py",
    "track_a_vision.py",
    "track_b_timeseries.py",
    "visualizer.py",
    "run_pipeline.py",
]


def build_bundle() -> Path:
    """테스트 코드나 문서를 배제하고 오직 src/ 핵심 소스 파일만 순서대로 통합합니다."""
    sections = [
        "================================================================================",
        "PROJECT: AI 모델 성능 진단 및 개선 파이프라인 (코디세이 A6-02)",
        "PURPOSE: Google NotebookLM 업로드용 순수 프로덕션 소스 코드 통합본",
        "INCLUDED: src/*.py (2단 주석 포함, 테스트/가이드 제외)",
        "================================================================================\n",
    ]

    for filename in ORDERED_FILES:
        file_path = SRC_DIR / filename
        if not file_path.exists():
            raise FileNotFoundError(f"필수 소스 파일을 찾을 수 없습니다: {file_path}")
        code = file_path.read_text(encoding="utf-8")
        sections.append(
            f"\n{'#' * 80}\n# FILE: src/{filename}\n{'#' * 80}\n\n{code.strip()}\n"
        )

    OUT_FILE.write_text("\n".join(sections), encoding="utf-8")
    return OUT_FILE


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    out = build_bundle()
    size_kb = out.stat().st_size / 1024.0
    print(f"NotebookLM 소스 통합 완료: {out.name} ({size_kb:.1f} KB, {len(ORDERED_FILES)} files)")


if __name__ == "__main__":
    main()
