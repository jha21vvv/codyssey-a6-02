"""트랙 A: Few-shot 이미지 전이 학습(Scratch CNN, Linear Probing, Fine-tuning) 및 오분류 추출 모듈."""

# [1차]: 최고 성능 시점의 모델 가중치를 독립 복제하기 위한 deepcopy와 타입 힌트를 임포트합니다.
# [2차]: 시험 점수가 가장 잘 나왔던 순간의 '기억 스냅샷'을 안전하게 복사해 두는 도구를 꺼내옵니다.
from copy import deepcopy
from typing import Any, Dict, List, Tuple

import numpy as np
# [1차]: PyTorch 신경망(nn), 배치 로더(DataLoader), 사전학습 비전 모델(torchvision.models)을 임포트합니다.
# [2차]: 인공신경망 블록, 문제지 배달부, 이미 120만 장을 공부한 ResNet18 두뇌를 불러옵니다.
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

from src.config import TrackAConfig
from src.diagnosis import diagnose_bias_variance


# [1차]: 사전학습 없이 3개 Conv-BN-ReLU-Pool 블록과 선형 분류기로 구성된 경량 CNN 베이스라인입니다.
# [2차]: 아무 배경지식 없이 처음부터 꽃 사진 30장만 보고 스스로 특징을 깨우쳐야 하는 '백지 신입생' 모델입니다.
class ScratchCNN(nn.Module):
    """사전 학습 없이 처음부터 학습하는 3-블록 경량 CNN 베이스라인 모델."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        # [1차]: 3채널 RGB 입력을 32 -> 64 -> 128 채널로 확장하며 공간 크기를 줄이는 특징 추출기입니다.
        # [2차]: 3x3 돋보기로 사진을 세 번 훑으면서 선·색감·모양 특징을 압축해 뽑아내는 눈(시각 피질)입니다.
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        # [1차]: 128차원 특징 벡터를 1차원으로 편 뒤 num_classes(8개) 로짓으로 매핑하는 분류기입니다.
        # [2차]: 눈이 뽑아낸 128개의 힌트를 종합해 8가지 꽃 중 무엇인지 최종 투표하는 판단 부서입니다.
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [1차]: 입력 텐서 x를 특징 추출기와 분류기 순서로 통과시켜 클래스별 점수(Logits)를 반환합니다.
        # [2차]: 사진을 눈으로 보고(features) 머리로 어떤 꽃인지 점수(classifier)를 매겨 내놓습니다.
        x = self.features(x)
        return self.classifier(x)


# [1차]: ImageNet 사전학습 ResNet18의 동결(requires_grad) 범위와 분류기 구조를 mode별로 구성합니다.
# [2차]: 이미 120만 장 사진을 본 베테랑(ResNet18)을 데려와, 어느 뇌 부위를 고정하고 어디만 새로 공부시킬지 세팅합니다.
def build_resnet18_transfer(
    num_classes: int,
    mode: str = "linear_probing",
    dropout: float = 0.4,
    pretrained: bool = True,
) -> nn.Module:
    """ResNet18 사전 학습 모델을 전이 학습 전략(mode)에 맞게 구성합니다.

    지원 모드:
    - linear_probing: 백본 전체 동결(requires_grad=False), 마지막 fc 레이어만 학습
    - finetune_basic: 전체 레이어 해제(Full Fine-tuning), 드롭아웃 미적용
    - finetune_improved: 하위 레이어(conv1~layer2) 동결, 상위 레이어(layer3~layer4)+fc만 해제 및 Dropout 적용
    """
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features

    # [1차]: Linear Probing — 백본 모든 가중치의 기울기 계산을 끄고, 새 출력층(fc)만 교체합니다.
    # [2차]: 베테랑의 눈(백본)은 그대로 얼려두고, 마지막 꽃 이름표 붙이는 손(fc)만 새로 가르칩니다.
    if mode == "linear_probing":
        for param in model.parameters():
            param.requires_grad = False
        model.fc = nn.Linear(in_features, num_classes)
    # [1차]: Full Fine-tuning — 모든 레이어의 requires_grad=True로 열어 전체 가중치를 미세 조정합니다.
    # [2차]: 베테랑의 뇌 전체를 열어 꽃 도감에 맞게 다시 공부시킵니다(데이터가 적으면 과적합 위험!).
    elif mode == "finetune_basic":
        for param in model.parameters():
            param.requires_grad = True
        model.fc = nn.Linear(in_features, num_classes)
    # [1차]: Improved Fine-tuning — 범용 하위층(conv1~layer2)은 동결, 고수준 상위층(layer3~layer4)+Dropout+fc만 학습합니다.
    # [2차]: 선·모서리 보는 기초 시력은 보존하고, 꽃잎 모양을 구분하는 고급 영역만 Dropout 안전장치와 함께 미세 조정합니다.
    elif mode == "finetune_improved":
        for param in model.parameters():
            param.requires_grad = False
        for name, param in model.named_parameters():
            if name.startswith(("layer3", "layer4")):
                param.requires_grad = True
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    else:
        raise ValueError(f"지원하지 않는 전이 학습 모드입니다: {mode}")

    return model


# [1차]: requires_grad=True인 학습 가능 파라미터 수와 전체 파라미터 수를 집계해 튜플로 반환합니다.
# [2차]: 전체 뇌세포 중에서 실제로 이번 공부에 참여하는 활성 뇌세포가 몇 개인지 세어봅니다.
def count_trainable_parameters(model: nn.Module) -> Tuple[int, int]:
    """모델의 (학습 가능 파라미터 수, 전체 파라미터 수)를 반환합니다."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


# [1차]: 추론 모드(eval + no_grad)로 DataLoader 전체를 평가하고, 필요 시 오분류 샘플의 메타데이터를 수집합니다.
# [2차]: 시험 채점 모드로 평균 오답률과 정답률을 매기고, 틀린 문제들은 오답 노트(misclassified)에 따로 적어둡니다.
def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: List[str] | None = None,
    collect_misclassified: bool = False,
) -> Tuple[float, float, List[Dict[str, Any]]]:
    """주어진 DataLoader에 대해 평균 Loss, 정확도, 그리고 선택적으로 오분류 샘플 목록을 반환합니다."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    misclassified: List[Dict[str, Any]] = []

    with torch.no_grad():
        for images, labels, paths in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            # [1차]: 로짓에 softmax를 적용해 클래스별 확률 분포를 구하고, 최대 확률(신뢰도)과 예측 클래스를 추출합니다.
            # [2차]: 점수를 0~100% 확신도로 변환해 모델이 가장 자신 있게 찍은 꽃 이름과 확신도를 기록합니다.
            probs = torch.softmax(logits, dim=1)
            confs, preds = torch.max(probs, dim=1)

            batch_size = labels.size(0)
            running_loss += float(loss.item()) * batch_size
            correct += int((preds == labels).sum().item())
            total += batch_size

            # [1차]: 예측(pred_idx)이 정답(true_idx)과 다른 샘플의 경로·신뢰도·정답확률을 오차 분석용으로 저장합니다.
            # [2차]: 틀린 사진의 주소, 원래 정답, 모델이 착각한 답, 그리고 얼마나 확신했는지를 오답 카드에 적습니다.
            if collect_misclassified:
                for i in range(batch_size):
                    true_idx = int(labels[i].item())
                    pred_idx = int(preds[i].item())
                    if pred_idx != true_idx:
                        misclassified.append(
                            {
                                "image_path": str(paths[i]),
                                "true_label": true_idx,
                                "true_name": class_names[true_idx] if class_names else str(true_idx),
                                "pred_label": pred_idx,
                                "pred_name": class_names[pred_idx] if class_names else str(pred_idx),
                                "confidence": round(float(confs[i].item()), 4),
                                "true_prob": round(float(probs[i, true_idx].item()), 4),
                            }
                        )

    avg_loss = running_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy, misclassified


# [1차]: 에폭 루프를 돌며 학습/검증 Loss·정확도를 기록하고, 최저 Validation Loss 가중치를 복원해 Test 평가합니다.
# [2차]: 교과서 공부 -> 모의고사 채점 -> 최고 성적 스냅샷 저장을 반복한 뒤, 가장 똑똑했던 상태로 수능(Test)을 봅니다.
def train_vision_experiment(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    class_names: List[str],
    epochs: int,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    experiment_name: str,
) -> Dict[str, Any]:
    """단일 비전 실험의 학습, Validation 추적, 최적 가중치 복원 및 Test 평가를 수행합니다."""
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    trainable_params, total_params = count_trainable_parameters(model)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "validation_loss": [],
        "train_acc": [],
        "validation_acc": [],
    }
    best_val_loss = float("inf")
    best_state = deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels, _ in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            # [1차]: 이전 기울기 초기화 -> 순전파 -> 손실 계산 -> 역전파 -> 가중치 갱신의 5단계 학습 스텝입니다.
            # [2차]: 지난 오답 메모 지우기 -> 문제 풀기 -> 채점 -> 틀린 원인 추적 -> 실력 업데이트의 한 바퀴입니다.
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            running_loss += float(loss.item()) * batch_size
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += batch_size

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)
        val_loss, val_acc, _ = _evaluate_loader(model, val_loader, criterion, device)

        history["train_loss"].append(round(train_loss, 5))
        history["validation_loss"].append(round(val_loss, 5))
        history["train_acc"].append(round(train_acc, 4))
        history["validation_acc"].append(round(val_acc, 4))

        # [1차]: Validation Loss가 역대 최저를 경신할 때마다 모델 가중치 스냅샷을 갱신합니다.
        # [2차]: 모의고사 성적이 최고 신기록을 세울 때마다 그때의 뇌 상태를 백업해 둡니다.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = deepcopy(model.state_dict())

    # [1차]: 저장해 둔 최적 가중치를 로드하여 단 한 번 Test 세트를 평가하고 편향/분산 진단을 수행합니다.
    # [2차]: 최고 컨디션의 백업을 불러와 실전 수능을 치르고, 건강검진(편향/분산 진단) 결과를 첨부합니다.
    model.load_state_dict(best_state)
    test_loss, test_acc, misclassified = _evaluate_loader(
        model,
        test_loader,
        criterion,
        device,
        class_names=class_names,
        collect_misclassified=True,
    )
    diagnosis = diagnose_bias_variance(
        history["train_loss"],
        history["validation_loss"],
        high_loss_threshold=1.0,
        gap_ratio_threshold=0.4,
        min_abs_gap=0.12,
    )

    return {
        "experiment_name": experiment_name,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "history": history,
        "best_validation_loss": round(best_val_loss, 5),
        "best_validation_acc": round(max(history["validation_acc"]), 4),
        "test_loss": round(test_loss, 5),
        "test_acc": round(test_acc, 4),
        "misclassified_count": len(misclassified),
        "misclassified_samples": misclassified,
        "diagnosis": diagnosis,
    }


# [1차]: 전이 학습 전략별로 적절한 옵티마이저(Adam vs 차등 학습률 AdamW)를 생성해 반환합니다.
# [2차]: 이미 훈련된 백본에는 작은 보폭(1e-4), 새 분류기에는 큰 보폭(1e-3)을 주는 맞춤형 학습 코치를 배정합니다.
def build_optimizer_for_mode(
    model: nn.Module,
    mode: str,
    config: TrackAConfig,
) -> torch.optim.Optimizer:
    """전이 학습 전략에 맞는 옵티마이저(단일 학습률 vs 차등 학습률)를 생성합니다."""
    if mode == "scratch":
        return torch.optim.Adam(model.parameters(), lr=config.lr_scratch)
    if mode == "linear_probing":
        return torch.optim.Adam(model.fc.parameters(), lr=config.lr_linear)
    if mode == "finetune_basic":
        return torch.optim.Adam(model.parameters(), lr=config.lr_finetune_basic)
    if mode == "finetune_improved":
        backbone_params = [
            p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("fc")
        ]
        head_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("fc")]
        return torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": config.lr_finetune_backbone},
                {"params": head_params, "lr": config.lr_finetune_head},
            ],
            weight_decay=config.weight_decay_improved,
        )
    raise ValueError(f"지원하지 않는 옵티마이저 모드입니다: {mode}")
