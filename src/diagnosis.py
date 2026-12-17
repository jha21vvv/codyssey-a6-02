"""편향/분산 자동 진단, 베이스라인 대비 개선율 정량화 및 오차 분석 통계 모듈."""

# [1차]: 요소별 등장 횟수를 자동 집계하는 Counter와 타입 힌트 도구를 임포트합니다.
# [2차]: 오답 원인 스티커가 종류별로 몇 장씩 붙었는지 빠르게 세어주는 계수기를 꺼내옵니다.
from collections import Counter
from typing import Any, Dict, List


# [1차]: 에폭별 Train/Validation Loss 기록을 받아 편향(High Bias)과 분산(High Variance) 상태를 자동 판별합니다.
# [2차]: 연습문제(Train)와 모의고사(Validation) 성적표를 보고 '공부 부족'인지 '기출 암기병'인지 진단하는 AI 의사 함수입니다.
def diagnose_bias_variance(
    train_losses: List[float],
    val_losses: List[float],
    high_loss_threshold: float = 0.8,
    gap_ratio_threshold: float = 0.35,
    min_abs_gap: float = 0.0,
) -> Dict[str, Any]:
    """Train Loss와 Validation Loss 격차를 기반으로 High Bias / High Variance 상태를 진단합니다."""
    # [1차]: 빈 리스트가 들어오면 인덱스 오류를 막기 위해 명시적으로 ValueError를 발생시킵니다.
    # [2차]: 성적표가 백지라면 진단을 내릴 수 없으니 바로 경고를 울립니다.
    if not train_losses or not val_losses:
        raise ValueError("train_losses와 val_losses는 비어 있을 수 없습니다.")

    # [1차]: 마지막 에폭의 Train/Validation Loss, 최저 Validation Loss, 절대 격차(gap), 상대 격차 비율을 계산합니다.
    # [2차]: 최종 연습 오답률, 최종 모의고사 오답률, 둘 사이의 점수 차이(격차)를 수치로 뽑아냅니다.
    final_train = float(train_losses[-1])
    final_val = float(val_losses[-1])
    best_val = float(min(val_losses))
    gap = final_val - final_train
    relative_gap = gap / max(abs(final_train), 1e-8)

    # [1차]: Train과 Validation Loss가 모두 임계치 이상이면 High Bias(과소적합)로 판정합니다.
    # [2차]: 연습문제도 못 풀고 모의고사도 못 풀면 '기초 실력 부족(과소적합)'으로 진단합니다.
    if final_train >= high_loss_threshold and final_val >= high_loss_threshold:
        status = "High Bias (Underfitting)"
        recommendation = "모델 복잡도 증가, 사전학습 백본 활용, 에폭 수 확대 또는 학습률 재조정"
    # [1차]: Validation Loss가 Train보다 최소 절대 격차 이상 크고 상대 격차 비율도 높으면 High Variance(과적합)로 판정합니다.
    # [2차]: 연습문제는 100점인데 모의고사만 뚝 떨어지면 '기출문제 통째 암기병(과적합)'으로 진단합니다.
    elif gap > min_abs_gap and relative_gap >= gap_ratio_threshold:
        status = "High Variance (Overfitting)"
        recommendation = "데이터 증강(Data Augmentation), Dropout/Weight Decay 정규화, Early Stopping 또는 부분 동결"
    # [1차]: 두 기준 모두에 해당하지 않으면 편향과 분산이 균형 잡힌 Balanced(Good Fit) 상태로 판정합니다.
    # [2차]: 연습과 모의고사 둘 다 오답이 적고 점수 차이도 작으면 '실전 준비 완료(건강)'로 진단합니다.
    else:
        status = "Balanced (Good Fit)"
        recommendation = "현재 편향과 분산의 균형이 양호함. 미세 튜닝 및 오차 분석 기반 데이터 품질 개선 유지"

    # [1차]: 리포트와 JSON 저장에 바로 활용할 수 있도록 진단 수치와 처방전을 딕셔너리로 반환합니다.
    # [2차]: 진단 결과와 해결 처방전을 깔끔한 '건강검진 결과표' 형태로 돌려줍니다.
    return {
        "final_train_loss": round(final_train, 6),
        "final_validation_loss": round(final_val, 6),
        "best_validation_loss": round(best_val, 6),
        "loss_gap": round(gap, 6),
        "relative_gap_ratio": round(relative_gap, 4),
        "diagnosis": status,
        "recommendation": recommendation,
    }


# [1차]: 낮을수록 좋은 오차 지표(MAE, RMSE, MAPE)에 대해 베이스라인 대비 개선율(%)을 계산합니다.
# [2차]: 기존 선수(베이스라인)보다 새 선수(딥러닝)가 실수를 몇 %나 줄였는지 계산하는 성적 비교기입니다.
def compute_improvement_pct(baseline_error: float, model_error: float) -> float:
    """오차 지표(MAE, RMSE, MAPE 등 낮을수록 좋은 지표) 기준 베이스라인 대비 개선율(%)을 계산합니다.

    양수(+%)면 모델이 베이스라인보다 우수(오차 감소), 음수(-%)면 열세(오차 증가)를 의미합니다.
    """
    # [1차]: 분모가 0 이하인 비정상 입력을 사전에 차단하여 ZeroDivisionError를 방어합니다.
    # [2차]: 0으로 나누는 수학적 오류를 막기 위해 기준 오차가 양수인지 먼저 확인합니다.
    if baseline_error <= 0:
        raise ValueError("baseline_error는 0보다 커야 합니다.")
    # [1차]: (기준 오차 - 모델 오차) / 기준 오차 * 100을 소수점 둘째 자리까지 반올림합니다.
    # [2차]: 오차가 10에서 4로 줄었다면 (10-4)/10 = +60.0% 개선되었다고 알려줍니다.
    return round(((baseline_error - model_error) / baseline_error) * 100.0, 2)


# [1차]: 높을수록 좋은 정확도(Accuracy) 지표에 대해 베이스라인 대비 상대 향상률(%)을 계산합니다.
# [2차]: 56% 맞히던 모델이 95.6% 맞히게 되었을 때 성적이 몇 %나 껑충 뛰었는지 계산합니다.
def compute_accuracy_gain_pct(baseline_acc: float, model_acc: float) -> float:
    """정확도(높을수록 좋은 지표) 기준 베이스라인 대비 상대 향상률(%) 및 퍼센트포인트 차이를 계산합니다."""
    if baseline_acc <= 0:
        return round(model_acc * 100.0, 2)
    return round(((model_acc - baseline_acc) / baseline_acc) * 100.0, 2)


# [1차]: 오분류 레코드 목록에서 tag 필드 빈도를 집계해 건수와 비율(%) 통계를 반환합니다.
# [2차]: 오답 노트에 붙은 원인 스티커들을 종류별로 모아 '가장 큰 실패 원인 1위'를 뽑아주는 통계표 생성기입니다.
def summarize_error_tags(error_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """오차 분석 태깅 레코드 리스트에서 카테고리별 건수와 비율 통계를 집계합니다."""
    total = len(error_records)
    counter = Counter(rec["tag"] for rec in error_records)
    breakdown = []
    # [1차]: 빈도 내림차순(most_common)으로 순회하며 각 태그의 건수와 백분율을 리스트에 담습니다.
    # [2차]: 가장 많이 틀린 원인부터 1등, 2등 순서대로 개수와 비중(%)을 정리합니다.
    for tag, count in counter.most_common():
        pct = round((count / total) * 100.0, 2) if total > 0 else 0.0
        breakdown.append({"tag": tag, "count": count, "percentage": pct})

    return {
        "total_misclassified_analyzed": total,
        "tag_breakdown": breakdown,
    }
