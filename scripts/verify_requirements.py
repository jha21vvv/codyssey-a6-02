"""평가자 원클릭 요구사항 검증 및 콘솔/JSON 시각적 리포트 러너."""

import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, List


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
DIAGRAM_DIR = PROJECT_ROOT / "diagrams"
STUDY_DIR = PROJECT_ROOT / "study"


def check_files_exist() -> Dict[str, Any]:
    """필수 산출물(코드, 4종 시각화, 다이어그램, 리포트, NotebookLM 소스) 존재 여부를 확인합니다."""
    required = [
        "README.md",
        "NOTEBOOKLM_FULL_SOURCE.txt",
        "src/config.py",
        "src/data_loader.py",
        "src/track_a_vision.py",
        "src/track_b_timeseries.py",
        "src/diagnosis.py",
        "src/visualizer.py",
        "src/run_pipeline.py",
        "outputs/experiment_results.json",
        "outputs/train_val_loss_curves.png",
        "outputs/ts_pred_vs_actual.png",
        "outputs/baseline_comparison_bar.png",
        "outputs/misclassified_gallery.png",
        "outputs/error_analysis_table.csv",
        "diagrams/01_overall_pipeline.png",
        "diagrams/02_transfer_learning_freezing.png",
        "diagrams/03_bias_variance_diagnosis.png",
        "diagrams/04_timeseries_leakage_prevention.png",
        "diagrams/05_cnn_vs_rnn_intuition.png",
        "diagrams/06_delta_vs_direct_forecasting.png",
        "study/PLAN.md",
        "study/DIAGNOSIS_REPORT.md",
        "study/ERROR_ANALYSIS.md",
        "study/BASELINE_COMPARISON.md",
        "study/스터디.md",
        "study/REPORT.md",
        "study/NOTEBOOKLM_GUIDE.md",
        "study/핵심_코드_스터디.md",
        "study/3개월차_주니어_완전정복_가이드.md",
    ]
    missing = [rel for rel in required if not (PROJECT_ROOT / rel).exists()]
    return {
        "name": "필수 산출물 및 4종 시각화 존재 여부",
        "passed": len(missing) == 0,
        "detail": f"{len(required) - len(missing)}/{len(required)} 파일 확인" + (f" (누락: {missing})" if missing else ""),
    }


def check_root_markdown_rule() -> Dict[str, Any]:
    """저장소 루트에 README.md 외의 .md 파일이 없는지 확인합니다."""
    root_mds = sorted(p.name for p in PROJECT_ROOT.glob("*.md"))
    passed = root_mds == ["README.md"]
    return {
        "name": "문서 배치 규칙 (루트 README.md 단독 유지)",
        "passed": passed,
        "detail": f"루트 .md 파일: {root_mds}",
    }


def check_markdown_image_paths() -> Dict[str, Any]:
    """모든 마크다운 문서에서 file:/// 절대경로 미사용 및 상대경로 이미지 실존 여부를 검증합니다."""
    md_files = [PROJECT_ROOT / "README.md"] + sorted(STUDY_DIR.glob("*.md"))
    abs_violations: List[str] = []
    broken_links: List[str] = []
    img_pattern = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")

    for md in md_files:
        if not md.exists():
            continue
        text = md.read_text(encoding="utf-8")
        if re.search(r"\]\(file:///", text):
            abs_violations.append(str(md.relative_to(PROJECT_ROOT)))
        for match in img_pattern.findall(text):
            if match.startswith(("http://", "https://")):
                continue
            resolved = (md.parent / match).resolve()
            if not resolved.exists():
                broken_links.append(f"{md.relative_to(PROJECT_ROOT)} -> {match}")

    passed = not abs_violations and not broken_links
    detail = "절대경로 0건, 깨진 이미지 링크 0건" if passed else f"절대경로={abs_violations}, 깨짐={broken_links}"
    return {
        "name": "마크다운 상대경로 이미지 무결성",
        "passed": passed,
        "detail": detail,
    }


def check_experiment_metrics() -> Dict[str, Any]:
    """experiment_results.json 및 error_analysis_table.csv의 정량 기준 충족 여부를 검증합니다."""
    res_path = OUTPUT_DIR / "experiment_results.json"
    csv_path = OUTPUT_DIR / "error_analysis_table.csv"
    if not res_path.exists() or not csv_path.exists():
        return {
            "name": "실험 정량 지표 & 오차 분석 30건+ 검증",
            "passed": False,
            "detail": "experiment_results.json 또는 error_analysis_table.csv 없음",
        }

    data = json.loads(res_path.read_text(encoding="utf-8"))
    train_per_class = data["track_a"]["train_per_class"]
    total_days = data["track_b"]["date_range"]["total_days"]
    n_baselines = len(data["track_b"]["baseline_metrics"])
    n_dl = len(data["track_b"]["dl_metrics"])

    with csv_path.open("r", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    n_errors = len(rows)

    checks = [
        train_per_class < 50,
        total_days >= 700,
        n_baselines >= 2,
        n_dl >= 2,
        n_errors >= 30,
    ]
    passed = all(checks)
    detail = (
        f"Few-shot={train_per_class}장/클래스(<50), "
        f"시계열={total_days}일(>=700), 베이스라인={n_baselines}종, "
        f"RNN={n_dl}종, 오차분석={n_errors}건(>=30)"
    )
    return {
        "name": "실험 정량 지표 & 오차 분석 30건+ 검증",
        "passed": passed,
        "detail": detail,
        "metrics_snapshot": {
            "track_a_best_acc": max(e["test_acc"] for e in data["track_a"]["experiments"]),
            "track_a_scratch_acc": data["track_a"]["experiments"][0]["test_acc"],
            "track_b_best_dl": min(data["track_b"]["dl_metrics"].items(), key=lambda kv: kv[1]["rmse"]),
            "error_analysis_rows": n_errors,
        },
    }


def run_unit_tests() -> Dict[str, Any]:
    """단위 테스트 스위트(tests/test_pipeline.py)를 실행하고 통과 여부를 반환합니다."""
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    ran_match = re.search(r"Ran (\d+) tests in ([0-9.]+)s", combined)
    summary = ran_match.group(0) if ran_match else f"exit_code={proc.returncode}"
    return {
        "name": "단위 테스트 자동화 (누수 방지 · 모델 · 지표)",
        "passed": proc.returncode == 0,
        "detail": summary,
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="코디세이 A6-02 평가자 원클릭 검증 러너")
    parser.add_argument("--json", action="store_true", help="JSON 포맷으로 검증 결과 출력")
    args = parser.parse_args()

    results = [
        check_files_exist(),
        check_root_markdown_rule(),
        check_markdown_image_paths(),
        check_experiment_metrics(),
        run_unit_tests(),
    ]
    all_passed = all(r["passed"] for r in results)

    payload = {
        "project": "codyssey-a6-02",
        "all_passed": all_passed,
        "passed_count": sum(1 for r in results if r["passed"]),
        "total_checks": len(results),
        "checks": results,
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print("=" * 78)
        print("  [평가자 검증 리포트] 코디세이 A6-02 AI 모델 성능 진단 및 개선 파이프라인")
        print("=" * 78)
        for idx, r in enumerate(results, 1):
            badge = "[PASS]" if r["passed"] else "[FAIL]"
            print(f" {idx}. {badge} {r['name']}")
            print(f"        -> {r['detail']}")
        print("-" * 78)
        status_txt = "ALL REQUIREMENTS PASSED (100%)" if all_passed else "SOME CHECKS FAILED"
        print(f" 최종 판정: {status_txt} ({payload['passed_count']}/{payload['total_checks']})")
        print("=" * 78)

    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
