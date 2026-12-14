# 물리와 프로그래밍 6조 팀 프로젝트 (Physics & AI Team Project)

동일 품종(샴고양이) 내에서 특정 반려동물 개체(`main_siamese_cat`)를 다른 샴고양이(`other_siamese_cat`) 및 기타 품종 고양이(`etc_cats`)와 구별하는 **개체 식별(Fine-Grained Pet Re-ID) AI 파이프라인** 프로젝트입니다.

---

## 📌 핵심 요약

| 구분 | 최신 구성 및 검증 결과 |
| --- | --- |
| **파이프라인** | **Stage 1** (`EXIF 보정 + YOLOv8n 크롭 + 512×512 Letterbox`) → **Stage 2** (`동결 DINOv2 ViT-S/14 + L-BFGS Linear Probe`) |
| **데이터셋** | 학습/검증 **1,126장** (`main` 92장 + `other` 21개체 572장 + `etc` 462장, 중복 10장 격리 시 **1,116장**) + 외부 신규 테스트 `main_siamese_cat_test` **20장** |
| **기본 모델 선정** | 3종 백본 × 2종 판별 방식 5-Fold Group CV → **`DINOv2 + Linear Probe`** (실험 2 기준 Hard AUC `0.9680`, Unseen FPR `1.22%`) |
| **224px 최종 (`E15`)** | `C=0.01`, `neg=5회`, `main=750장`, `rot=±30°`, `hflip=50%` → Reserved Holdout F1 `0.606→0.812`, FPR `39.2%→10.3%` |
| **448px 고도화 (`R448`)** | `448×448`, `C=0.5`, `pos=0회`, `neg=5회`, `rot=±10°`, `hflip=75%` + 중복 격리 → 5-Fold Hard AUC **`0.9757`**, FPR **`1.96%`** / **40장 외부 테스트 38/40 (95.0%, 오탐 0건)** |

---

## 📁 디렉토리 구조

```text
physics_programing_team_project/
├── .agents/
│   └── rules/
│       └── project_rules.md          # 팀 프로젝트 세부 규칙
├── .venv/                            # 파이썬 가상환경 (Git 제외)
├── 데이터/                           # 구글 드라이브 원본 이미지 (Git 제외)
│   ├── main_siamese_cat/             # 대상 고양이 (92장)
│   ├── other_siamese_cat/            # 다른 샴고양이 21개체 폴더 (572장)
│   ├── etc_cats/                     # 기타 품종 고양이 (462장)
│   └── main_siamese_cat_test/        # 외부 신규 촬영 테스트 (20장)
├── data/
│   ├── raw/                          # 예비 원본 데이터 폴더
│   └── processed/                    # Stage 1 전처리 완료(512×512) + manifest.json
├── checkpoints/                      # 학습된 모델 가중치 (best_baseline.pt, best_r448.pt, yolov8n.pt)
├── outputs/                          # 실험 결과 JSON, 임베딩 캐시, 테스트 그리드 PNG
├── notebooks/
│   └── dinov2_generalization_duplicate_fix.ipynb  # Colab 재현·중복 격리·해상도 탐색 노트북
├── src/
│   ├── config.py                     # 전역 경로, Google Drive ID 및 하이퍼파라미터 설정
│   ├── dataset.py                    # EXIF 보정, Letterbox 패딩, 온라인 증강, GroupKFold 분할
│   ├── drive_sync.py                 # 구글 드라이브(6조 팀플) 연동 및 동기화
│   ├── preprocess.py                 # Stage 1: EXIF 보정 + YOLOv8n 고양이 크롭 전처리
│   ├── prepare_dataset.py            # 증분 전처리 및 백업 준비
│   ├── experiment_splits.py          # Manifest 대조, 그룹 감사, 고정 분할
│   ├── embedding_cache.py            # 동결 DINOv2 특징 벡터 캐싱 및 재사용
│   ├── linear_probe.py               # LogisticRegression 학습, 검증 지표, 임계값 보정
│   ├── train_baseline.py             # Stage 2: 3종 백본 × 2종 판별 5-Fold Group CV 비교
│   ├── tune_hyperparameters.py       # E00~E23 순차 하이퍼파라미터 탐색
│   ├── train_e15.py                  # E15(224px) 단독 학습 및 체크포인트 저장
│   ├── train_r448.py                 # R448(448×448 + 중복 격리) 검증·재학습 및 저장
│   ├── generalization_study.py       # 일반화 연구 파이프라인 (중복 감사·해상도·Nested 진단)
│   ├── group_validation.py           # GroupKFold / StratifiedGroupKFold 분할 검증
│   ├── study_audit.py                # 데이터 무결성·중복 격리 감사
│   ├── study_data.py                 # 데이터셋 아카이브 복원 및 검증
│   ├── study_history.py              # 과거 실험 조건 복원 및 재평가
│   ├── study_statistics.py           # 부트스트랩 구간 및 통계 요약
│   ├── analyze_results.py            # E00~E23 결과 그래프 PNG 생성
│   ├── plot_generalization.py        # 일반화 연구 그래프 생성
│   ├── predict.py                    # 단일 이미지 판별 추론 CLI
│   ├── test_random_samples.py        # 클래스별 랜덤/외부 폴더 테스트 및 결과 그리드 생성
│   ├── test_study_model.py           # 일반화 연구 모델 테스트 CLI
│   └── main.py                       # 프로젝트 환경 점검 진입점
├── tests/                            # 단위 테스트 (pytest 30개 통과)
│   ├── test_project_setup.py
│   ├── test_pipeline.py
│   ├── test_prepare_dataset.py
│   ├── test_embedding_cache.py
│   ├── test_hyperparameters.py
│   └── test_study_release.py
├── QA_PREPARATION.md                 # 발표 Q&A 대비 50문항 및 핵심 수치 요약
├── REVIEW.md                         # 코드·검증 정밀 검토 보고서
├── GEMINI.md                         # 프로젝트 에이전트 룰
├── AGENTS.md                         # 에이전트 협업 가이드라인
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 🚀 설치 및 파이프라인 실행 방법 (Windows PowerShell)

### 1. 환경 준비 및 단위 테스트
```powershell
git clone https://github.com/BYHadong/physics_programing_team_project.git
cd physics_programing_team_project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest
```

### 2. Stage 1: 데이터 전처리 (EXIF 보정 + YOLOv8n 크롭 + 512×512 패딩)
```powershell
.\.venv\Scripts\python.exe src\preprocess.py
```

### 3. Stage 2: 모델 학습
```powershell
# (1) 3종 백본 × 2종 판별 방식 비교 (5-Fold Group CV)
.\.venv\Scripts\python.exe src\train_baseline.py --main-target-count 500

# (2) 224px 최종 선정 설정(E15) 단독 학습
.\.venv\Scripts\python.exe -m src.train_e15 --source 데이터 --processed data\processed --output Cat_Project_Backup --run-id dinov2-e15-1121-01

# (3) 448×448 고도화 모델(R448 + 중복 격리) 최신 데이터 학습 (추천)
.\.venv\Scripts\python.exe src\train_r448.py
```

### 4. 추론 및 그리드 테스트
```powershell
# 단일 이미지 판별 (R448 체크포인트 사용)
.\.venv\Scripts\python.exe src\predict.py "판별할_이미지.jpg" --checkpoint "checkpoints\best_r448.pt"

# HF Hub 경고 없이 로컬 캐시로 빠르게 실행하려면 오프라인 모드 사용
$env:HF_HUB_OFFLINE="1"; .\.venv\Scripts\python.exe src\predict.py "판별할_이미지.jpg" --checkpoint "checkpoints\best_r448.pt"

# 외부 신규 테스트 20장 + Other 10장 + ETC 10장 = 총 40장 그리드 테스트
.\.venv\Scripts\python.exe src\test_random_samples.py `
  --checkpoint "checkpoints\best_r448.pt" `
  --main-dir "데이터\main_siamese_cat_test" `
  --n-main 20 --n 10 --random

# 학습 데이터 내 Strict Holdout 테스트 (평가 개체/그룹 완전 제외 후 재학습)
.\.venv\Scripts\python.exe src\test_random_samples.py --random --strict-holdout
```

---

## 🧠 단계별 모델 설계 및 실험 결과

### 1. Stage 1: 전처리 파이프라인
1. **방향·채널 보정**: `ImageOps.exif_transpose`로 모바일 EXIF 회전 태그를 보정하고 RGBA PNG를 RGB 3채널로 통일했습니다.
2. **고양이 영역 탐지**: `YOLOv8n`(COCO `cat` class 15, `conf=0.20`, `area×conf` 최대 박스)으로 여백 12%를 포함해 크롭했습니다. 탐지 성공률은 **1,111장 기준 94.7%**, **1,126장 기준 94.8%**이며 미탐지(5.2~5.3%) 이미지는 원본 전체를 유지합니다.
3. **비율 유지 패딩**: `letterbox_square`로 원본 종횡비를 유지한 `512×512` 정사각형 이미지를 생성해 배경 편향을 차단했습니다.

### 2. Stage 2: 기본 모델 선정 (`3 백본 × 2 판별 방식`, 5-Fold Group CV)
소량 데이터 과적합을 막기 위해 사전학습 백본을 동결(`requires_grad_(False)`)하고, `other_siamese_cat` 21개체를 개체 단위로 분할해 미확인 샴고양이 구분력(**Hard ROC-AUC**)을 비교했습니다.

- **비교 백본**: `MegaDescriptor-S-224`, **`DINOv2`**(`vit_small_patch14_dinov2.lvd142m`), `ConvNeXt-Tiny`
- **판별 방식**: `prototype_cosine`(평균 임베딩 코사인 유사도) vs **`linear_probe`**(`LogisticRegression`)

| 실험 단계 | 주요 설정 (데이터 · 증강 · 임계값) | Hard AUC (vs 다른 샴) | Overall AUC | Best F1 | Precision / Recall | Unseen FPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **실험 1 (초기)** | `main` 30장(총 1,064장), 대칭 증강 7회 | 0.9939 | 0.9966 | 0.9492 | 0.9655 / 0.9333 | 0.17% |
| **실험 2 (확장)** | **`main` 77장**(총 1,111장), 대칭 증강 7회, `thr=0.8718` | **0.9680** | **0.9819** | **0.8276** | **0.8824** / 0.7792 | **1.22%** |
| **실험 3 (비대칭)** | `main` 77→500장 증강, `other/etc` 1회, `thr=0.7019` | 0.9584 | 0.9764 | 0.7619 | 0.7033 / **0.8312** | 4.55% |

- **선정 모델**: 모든 실험에서 1위를 기록한 **`DINOv2 + Linear Probe`** 선정.
- **Strict Holdout & 강건성 검증**:
  - 30장 랜덤 `Strict Holdout`(812장 재학습): **30/30 (100%)** (`main` 74.45~97.64%, `other` 8.45~48.04%, `etc` 0.01~15.28%)
  - 배경만 남긴 마스킹 테스트: 평균 예측 확률 **`8.65%`**(오판 0%) → 배경 치트키 없음 확인
  - 화질 저하(`128px + JPEG Q35`) 테스트: 정답률 **`93.3%`** 유지 → 화질·포맷 도메인 편향 없음 확인

### 3. Stage 3: 하이퍼파라미터 실험 (`E00~E23`, 224px)
`MAIN` 고양이에도 **촬영 날짜·장면 단위 그룹 분할 + Reserved Holdout 선분리**를 엄격히 적용해 연사 누출을 차단한 뒤, 고정 조건(`L-BFGS`, `max_iter=1000`, Binary Cross-Entropy + L2, `class_weight="balanced"`, `BATCH_SIZE=32`, L2 특징 정규화, `seed=42`) 아래 순차 탐색을 수행했습니다.

| 실험 단계 | 탐색 항목 | 선정 조건 (`E15`) |
| --- | --- | --- |
| E01–E05 | `LogisticRegression` L2 규제 강도 `C` | **`0.01`** (FPR `32.84% → 9.05%`) |
| E06–E09 | 음성 추가 증강 횟수 | **`5회`** (원본 1회 + 추가 5회) |
| E10–E12 | 양성(`MAIN`) 목표 수량 | **`Fold별 750장`** (원본 포함) |
| E13–E15 | 회전 범위 | **`±30°`** |
| E16–E20 | 좌우 반전 확률 | **`50%`** (0% 시 오탐 33→123건 폭증) |
| E21–E23 | 상위 조건 조합 재검증 | **`E15` 유지** |

- **Reserved Group Holdout (`E00` vs `E15`)**:
  - `E00` (기준): Hard AUC `0.998`, Recall `1.000`, F1 `0.606`, Precision `0.435`, **Unseen Siamese FPR `39.2%`**
  - **`E15` (최종)**: Hard AUC `0.976`, Recall **`0.933`**, F1 **`0.812`**, Precision **`0.718`**, **Unseen Siamese FPR `10.3%`** (오탐률 약 1/4로 감소)

### 4. Stage 4: 고도화 모델 (`R448`, 448×448 + 중복 격리, 최신 1,126장)
최신 데이터(`main` 92장 포함 1,126장)에 `other_siamese_cat` 중복 복사본 10장 격리(`--quarantine-other-copies`, 유효 1,116장)와 해상도 탐색(`224 / 336 / 448`)을 적용해 **`R448`**(`448×448`, `C=0.5`, `pos=0회`, `neg=5회`, `rot=±10°`, `hflip=75%`)을 학습했습니다.

- **5-Fold `StratifiedGroupKFold` (`outputs/r448_metrics.json`)**:
  - Hard AUC **`0.9757`**, Overall AUC **`0.9862`**, F1 **`0.8444`** (`thr=0.7579`), Precision **`0.8636`**, Recall **`0.8261`**, Unseen Siamese FPR **`1.96%`**
  - *(중복 미격리 1,126장 기준: Hard AUC `0.9769`, F1 `0.8466`, Unseen FPR `2.80%`)*
- **40장 외부 실전 테스트** (`main_siamese_cat_test` 20장 + `other` 10장 + `etc` 10장):
  - **전체 정확도 38/40 (95.0%)**: Main **18/20 (90.0%)**, Other **10/10 (100%)**, ETC **10/10 (100%)**, **오탐(FP) 0건**
  - 미탐 2건은 어두운 택배 상자 저조도(`p=0.34`) 및 거꾸로 누운 자세 + YOLO 미탐지(`p=0.49`) 사례입니다.
  - 결과 그리드(`outputs/random_sample_test_grid.png`) 테두리 범례: **초록 테두리 = `MAIN` 예측 / 빨간 테두리 = `OTHER` 예측**

---

## ☁️ Colab 재현 및 Google Drive 연동

- **Colab 노트북**: [notebooks/dinov2_generalization_duplicate_fix.ipynb](notebooks/dinov2_generalization_duplicate_fix.ipynb)
- **팀 프로젝트 폴더**: `물리와 인공지능 / 6조 팀플` (`1SZmXRpx9VWUT0LKS4VNqpTXXFaU4QQwl`)
- **데이터 폴더**: `6조 팀플 / 데이터` (`1O7FLglb-CYOe0rZsfLJEmlngQmv-Pxrl`)
  - `main_siamese_cat`: `1Q-8uPv-239ygJE3PmwnSl7RdB7ARK3SC`
  - `other_siamese_cat`: `1JcFD6ELcFM3LXj9jeJxANFGfZDBGZKv-`
  - `etc_cats`: `1wvugYpIN8BpsqCzt0dsaR3LWEl4hiKJX`

```powershell
.\.venv\Scripts\python.exe src\drive_sync.py
```

---

## ⚠️ 한계점 및 향후 과제

1. **데이터셋 다양성**: 특정 촬영 날짜·실내 조명 환경 비중이 높아, 극단적 저조도·역광·신규 장소 데이터 추가 확보 필요
2. **YOLO 미탐지 예외 (`5.2~5.3%`)**: 거꾸로 누운 자세나 극단적 클로즈업 시 탐지 실패 → 상위 탐지기(`YOLOv8m/l`)·고양이 얼굴 특화 탐지기·TTA 도입 필요
3. **검증 과정의 선택 편향**: 개발 데이터 교차검증 기반 하이퍼파라미터 선정 → Nested CV 전면 적용 및 독립 외부 테스트셋 확대 필요
4. **동결 백본의 표현력 상한**: 데이터 추가 확보 시 LoRA 또는 ViT 상위 블록 부분 미세조정(Partial Fine-tuning)과 성능 비교 필요

---

## 📚 관련 문서
- [발표 Q&A 대비 50문항 (QA_PREPARATION.md)](QA_PREPARATION.md)
- [최종 코드·검증 검토 보고서 (REVIEW.md)](REVIEW.md)
- [프로젝트 에이전트 규칙 (GEMINI.md)](GEMINI.md) · [협업 가이드라인 (AGENTS.md)](AGENTS.md)
