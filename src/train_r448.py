"""
최신 데이터셋(데이터/main_siamese_cat 등)을 대상으로 노트북에서 선정된
R448 하이퍼파라미터 및 중복 격리(--quarantine-other-copies) 프로토콜을 적용해
동결 DINOv2 Linear Probe 모델을 검증·재학습하고 결과를 저장하는 스크립트.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Dict

import torch
from threadpoolctl import threadpool_limits

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    BACKBONE_MODELS,
    BASE_DIR,
    BATCH_SIZE,
    CHECKPOINTS_DIR,
    DINO_BACKBONE_ID,
    DINO_BACKBONE_KEY,
    GROUP_CV_FOLDS,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_SEED,
    SOURCE_DATA_DIR,
)
from src.embedding_cache import EmbeddingCache
from src.experiment_splits import load_manifest, source_index
from src.group_validation import check_partition, choose_folds
from src.linear_probe import (
    Hyperparameters,
    checkpoint_payload,
    fit_probe,
    fold_scores,
    thresholds_from_validation,
)
from src.study_audit import scan_dataset
from src.train_baseline import load_backbone, set_seed

DEFAULT_RUN_ID = "dinov2-duplicate-fix-1126-01"
R448_IMAGE_SIZE = 448
FPR_TARGETS = (0.01, 0.05, 0.10)
R448_PARAMS = Hyperparameters(
    c=0.5,
    main_target_count=None,
    positive_aug_passes=0,
    neg_aug_passes=5,
    rotation_degrees=10.0,
    hflip_probability=0.75,
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def train_r448_model(
    source_dir: Path = SOURCE_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    checkpoint_path: Path = CHECKPOINTS_DIR / "best_r448.pt",
    metrics_path: Path = OUTPUTS_DIR / "r448_metrics.json",
    cache_dir: Path = OUTPUTS_DIR / "r448_cache",
    backup_dir: Path = BASE_DIR / "Cat_Project_Backup",
    run_id: str = DEFAULT_RUN_ID,
    image_size: int = R448_IMAGE_SIZE,
    quarantine_other_copies: bool = True,
) -> Dict:
    """
    업데이트된 전처리 데이터(manifest.json)를 기반으로 노트북의 R448 설정을 적용해
    Group CV 검증 후 전체 유효 데이터로 재학습하고 로컬 및 Cat_Project_Backup/results에 저장합니다.

    매개변수:
        source_dir: 원본 데이터 폴더 경로
        processed_dir: Stage 1 전처리 완료 폴더 경로
        checkpoint_path: 로컬 기본 체크포인트(.pt) 저장 경로
        metrics_path: 로컬 평가 요약 JSON 저장 경로
        cache_dir: 임베딩 캐시 디렉토리
        backup_dir: Cat_Project_Backup 루트 경로
        run_id: Cat_Project_Backup 내부 저장 실행 ID
        image_size: 백본 입력 해상도 (기본 448)
        quarantine_other_copies: other_siamese_cat 중복 복사본 자동 격리 여부

    반환값:
        검증 지표 및 학습 요약 딕셔너리
    """
    set_seed(RANDOM_SEED)
    manifest_path = processed_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"전처리 manifest.json이 없습니다: {manifest_path}\n"
            "먼저 `python src/preprocess.py`를 실행하세요."
        )

    records = load_manifest(manifest_path)
    manifest_hash = sha256(manifest_path.read_bytes()).hexdigest()
    originals = source_index(source_dir)
    digest, groups, excluded, _, audit = scan_dataset(
        records,
        processed_dir,
        originals,
        manifest_hash,
        quarantine_other_copies=quarantine_other_copies,
    )
    if audit["exact_or_review_conflicts"]:
        raise ValueError("미해결 중복 또는 개체 ID 충돌이 존재합니다.")

    eligible = sorted(set(range(len(records))).difference(excluded))
    folds, splitter_comparisons, fold_method = choose_folds(
        records, groups, eligible, maximum=GROUP_CV_FOLDS
    )
    if not folds:
        raise ValueError("유효한 Group CV Fold를 구성하지 못했습니다. 그룹 분포를 확인하세요.")
    for fold in folds:
        check_partition(records, groups, fold["train"], fold["validation"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(
        f"[R448 학습 시작] run_id={run_id} | Device: {device} ({gpu_name}) | "
        f"전체 {len(records)}장 (학습 유효 {len(eligible)}장, 중복 격리 {len(excluded)}장) | "
        f"분할: {fold_method} ({len(folds)}-Fold) | 해상도: {image_size}x{image_size}"
    )

    model, _ = load_backbone(DINO_BACKBONE_ID, device)
    cache = EmbeddingCache(
        cache_dir,
        records,
        processed_dir,
        digest,
        DINO_BACKBONE_ID,
        model,
        image_size,
        BATCH_SIZE,
        device,
    )

    with threadpool_limits(limits=1):
        oof_scores, fold_counts = fold_scores(
            cache, eligible, folds, R448_PARAMS, method="linear_probe"
        )
        oof_classes = [records[i]["class_name"] for i in eligible]
        policies = thresholds_from_validation(oof_classes, oof_scores, fpr_targets=FPR_TARGETS)
        max_f1_metrics = policies["max_f1"]
        threshold = float(max_f1_metrics["threshold"])

        classifier, prototype, train_counts = fit_probe(cache, eligible, R448_PARAMS)

    metadata = {
        "run_id": run_id,
        "selected_experiment": "R448",
        "threshold_policy": "max_f1",
        "manifest_sha256": manifest_hash,
        "dataset_digest": digest,
        "study_quarantined": excluded,
        "fold_method": fold_method,
        "fold_count": len(folds),
        "training_counts": train_counts,
        "excluded_count": len(excluded),
        "class_counts": audit["class_counts"],
        "group_counts": audit["group_counts"],
        "hyperparameters": asdict(R448_PARAMS),
        "metrics": max_f1_metrics,
    }
    payload = checkpoint_payload(
        DINO_BACKBONE_KEY,
        DINO_BACKBONE_ID,
        image_size,
        "linear_probe",
        classifier,
        prototype,
        threshold,
        metadata,
    )

    # 1. 로컬 기본 체크포인트 저장
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, checkpoint_path)

    # 2. Cat_Project_Backup/results/<run_id>/ 및 checkpoints/<run_id>/ 저장
    backup_results_dir = backup_dir / "results" / run_id
    backup_ckpt_in_results = backup_results_dir / "final_model.pt"
    backup_ckpt_in_ckpts = backup_dir / "checkpoints" / run_id / "final_model.pt"
    for target_ckpt in (backup_ckpt_in_results, backup_ckpt_in_ckpts):
        target_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, target_ckpt)

    experiment_config = {
        "run_id": run_id,
        "experiment": "R448",
        "backbone_key": DINO_BACKBONE_KEY,
        "backbone_id": DINO_BACKBONE_ID,
        "image_size": image_size,
        "method": "linear_probe",
        "threshold_policy": "max_f1",
        "fpr_targets": list(FPR_TARGETS),
        "quarantine_other_copies": quarantine_other_copies,
        "parameters": asdict(R448_PARAMS),
        "seed": RANDOM_SEED,
        "folds": len(folds),
        "fold_method": fold_method,
        "manifest_sha256": manifest_hash,
        "dataset_digest": digest,
        "device": f"{device} ({gpu_name})",
        "available_backbones": BACKBONE_MODELS,
    }
    best_hyperparameters = {
        "experiment": "R448",
        "image_size": image_size,
        "parameters": asdict(R448_PARAMS),
        "validation_metrics": max_f1_metrics,
        "validation_threshold_policies": policies,
    }
    fold_indices_payload = {
        "eligible": eligible,
        "excluded": excluded,
        "fold_method": fold_method,
        "folds": folds,
        "fold_counts": fold_counts,
        "splitter_comparison": splitter_comparisons,
    }
    summary = {
        "run_id": run_id,
        "device": f"{device} ({gpu_name})",
        "experiment": "R448",
        "backbone_id": DINO_BACKBONE_ID,
        "image_size": image_size,
        "fold_method": fold_method,
        "fold_count": len(folds),
        "total_records": len(records),
        "eligible_records": len(eligible),
        "excluded_records": len(excluded),
        "class_counts": audit["class_counts"],
        "group_counts": audit["group_counts"],
        "training_counts": train_counts,
        "hyperparameters": asdict(R448_PARAMS),
        "validation_metrics_max_f1": max_f1_metrics,
        "validation_threshold_policies": policies,
        "checkpoint_path": str(checkpoint_path),
        "backup_results_model_path": str(backup_ckpt_in_results),
        "backup_checkpoints_model_path": str(backup_ckpt_in_ckpts),
    }

    _write_json(backup_results_dir / "experiment_config.json", experiment_config)
    _write_json(backup_results_dir / "best_hyperparameters.json", best_hyperparameters)
    _write_json(backup_results_dir / "final_model_metrics.json", summary)
    _write_json(backup_results_dir / "data_audit.json", audit)
    _write_json(backup_results_dir / "fold_indices.json", fold_indices_payload)
    _write_json(metrics_path, summary)

    print("\n" + "=" * 72)
    print(f"  R448 Group CV ({len(folds)}-Fold) 검증 결과 요약 ({run_id})")
    print("=" * 72)
    print(f"  - Hard Siamese ROC-AUC : {max_f1_metrics['hard_siamese_roc_auc']:.4f}")
    print(f"  - Overall ROC-AUC      : {max_f1_metrics['overall_roc_auc']:.4f}")
    print(f"  - Best F1 (max_f1)     : {max_f1_metrics['f1']:.4f} (threshold={threshold:.4f})")
    print(
        f"  - Precision / Recall   : "
        f"{max_f1_metrics['precision']:.4f} / {max_f1_metrics['recall']:.4f}"
    )
    print(f"  - Unseen Siamese FPR   : {max_f1_metrics['unseen_siamese_fpr'] * 100:.2f}%")
    print(
        f"  - 학습 사용 수량       : 양성 {train_counts['positive_original']}장(증강 {train_counts['positive_training']}) / "
        f"음성 {train_counts['negative_original']}장(증강 {train_counts['negative_training']}) "
        f"[격리 {len(excluded)}장]"
    )
    print("=" * 72)
    print(f"[로컬 체크포인트]        {checkpoint_path}")
    print(f"[Backup results 모델]    {backup_ckpt_in_results}")
    print(f"[Backup checkpoints 모델]{backup_ckpt_in_ckpts}")
    print(f"[메트릭 JSON 저장]       {metrics_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="노트북 R448 하이퍼파라미터 기반 DINOv2 Linear Probe 재학습"
    )
    parser.add_argument("--source", type=Path, default=SOURCE_DATA_DIR, help="원본 데이터 폴더")
    parser.add_argument("--processed", type=Path, default=PROCESSED_DATA_DIR, help="전처리 폴더")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINTS_DIR / "best_r448.pt",
        help="로컬 체크포인트 저장 경로",
    )
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=OUTPUTS_DIR / "r448_metrics.json",
        help="평가 JSON 저장 경로",
    )
    parser.add_argument(
        "--backup-dir",
        type=Path,
        default=BASE_DIR / "Cat_Project_Backup",
        help="Cat_Project_Backup 폴더 경로",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=DEFAULT_RUN_ID,
        help="Cat_Project_Backup/results 하위 실행 ID",
    )
    parser.add_argument(
        "--no-quarantine",
        action="store_true",
        help="other_siamese_cat 중복 복사본 격리 비활성화",
    )
    args = parser.parse_args()

    train_r448_model(
        source_dir=args.source,
        processed_dir=args.processed,
        checkpoint_path=args.checkpoint,
        metrics_path=args.metrics_out,
        backup_dir=args.backup_dir,
        run_id=args.run_id,
        quarantine_other_copies=not args.no_quarantine,
    )


if __name__ == "__main__":
    main()
