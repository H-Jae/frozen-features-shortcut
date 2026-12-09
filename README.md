# Does Freezing Pretrained Features Mitigate Shortcut Learning?

XAI(AI3008) 팀 프로젝트에서 전형재가 돌린 실험 전부. 제안서(10/23)부터 본 실험(10/31), 추가 분석(12/6), 개입 실험(12/8 새벽), A 몫(12/8 저녁 ~ 12/9 새벽)까지 코드, 숫자, 그림, 문서를 다 넣음.
B 몫(4090) 결과는 여기 없음. 혁수 저장소 [hyukddddu/gpu-b-result](https://github.com/hyukddddu/gpu-b-result/releases/tag/release)에 있음.

## 먼저 볼 것

[`실험_전체_모음.pdf`](실험_전체_모음.pdf) 한 권에 다 들어 있음. 첫 두 쪽이 목차랑 전체 실험 표(언제, 뭘 물었고, 뭐가 나왔는지, 어느 문서 몇 절인지)이고, 그 뒤로 아래 문서 7개를 시간 순서대로 붙임. PDF 책갈피로 문서 사이를 건너뛸 수 있음.

| 문서 | 날짜 | 내용 |
|---|---|---|
| `docs/01_제안서_1023.pdf` | 10/23 | 제출한 제안서 |
| `docs/02_실험보고서_1031` | 10/31, 11/2 | 본 실험 27개 전체 보고서 + LP 60에폭 후속 |
| `docs/03_초보자용_설명서_AtoZ_1103` | 11/3 | 실험을 처음부터 풀어 쓴 학습 자료 |
| `docs/04_조원공유_1117` | 11/17 | 제안서부터 결과까지 요약 |
| `docs/05_추가실험_1206_1208` | 12/6, 12/8 | 12/6 분석 1~5절, 12/8 새벽 개입 실험 6절 |
| `docs/06_A몫_결과_1208_1209` | 12/8, 12/9 | A 몫 depth, cues, 설명 방법 20가지 + fixcues 6절 |
| `docs/07_발표구성안_1208` | 12/8 밤 | 실험 한 표, 가설별 답, 슬라이드 순서안, 예상 질문 |

PDF랑 HTML은 내용 같음. 표 복사할 땐 HTML이 편함.
`docs/처음_주제정하기/`는 10월에 주제 고를 때 쓴 비교 문서, `docs/제안서_소스/`는 제안서 tex·bib 원본임.

follow는 전부 corrected following(틀린 색 붙였을 때 그 색 클래스로 간 비율 − 패치 없을 때 그 클래스로 간 비율). 대괄호랑 ±는 seed 3개로 낸 95% CI.

## 폴더

```
실험_전체_모음.pdf      문서 7개 + 목차·전체 실험 표
docs/                   문서 원본 (PDF, HTML), _합치기.py로 모음 PDF 다시 만듦
*.py                    본 실험 + 12/6, 12/8 실험 코드 (이 폴더에서 실행)
results/                본 실험·12/6·12/8 숫자(csv, json)와 그림(png)
runs/final/             본 실험 27개 모델별 설정, 학습 로그, test logits, IG (npz)
runs/tune/              학습률·weight decay 고른 기록
runs/lplong/            LP 60에폭 후속
runs/depth/             12/8 새벽 얼리는 깊이 실험 (head만, layer4+head)
a_share/                A 몫 + fixcues 결과 (코드는 박준하 저장소)
README_main_experiment.md   본 실험 코드 설명, 환경, 실행 순서 (영어, 11/19에 쓴 것)
```

## 본 실험 (10/31 ~ 11/2)

CIFAR-10 224px, 오른쪽 아래 24×24 색 패치, 클래스마다 색 하나. 학습 때 p 확률로 라벨과 맞는 색을 붙임. ResNet-18을 scratch, LP, FT 세 가지로, p .10/.90/.99, seed 3개 = 27개 학습함.
코드 설명, 환경, 실행 순서는 [`README_main_experiment.md`](README_main_experiment.md)에 있음. GPU 없이도 `python analyze.py`로 숫자 전부 다시 낼 수 있음.

## 12/6 추가 분석, 12/8 새벽 개입 실험

새로 학습한 건 12/8의 `freeze_depth.py`(head만, layer4 + head)와 `intervene.py`의 head 다시 맞추기뿐이고, 나머지는 본 실험 체크포인트 그대로 씀.

| 코드 | 날짜 | 하는 일 | 결과 |
|---|---|---|---|
| `ig_paired.py` | 12/6 | 같은 사진에 맞는 색 / 틀린 색 붙여 짝지은 IG 계산 (GPU) | `runs/final/*/ig_paired.npz` |
| `analyze_paired.py` | 12/6 | 짝지은 IG 집계 | `results/ig_paired_summary.json` |
| `feat_decomp.py` | 12/6 | dM = \|v\|·\|dh\|·cos 분해, scratch·LP·FT 행동 지표 | `results/feat_decomp.json` |
| `figs_paired.py` | 12/6 | 12/6 그림 3장 | `results/figures/paired_*.png` |
| `intervene.py` | 12/8 | 색 방향 지우기, head만 p=.10으로 다시 맞추기 | `results/intervene.json` |
| `freeze_depth.py` | 12/8 | layer4 + head만 풀어서 학습 | `runs/depth/`, `results/freeze_depth.json` |
| `figs_1208.py` | 12/8 | 12/8 그림 1장 | `results/fig_1208.png` |

## A 몫 (12/8 저녁 ~ 12/9 새벽)

준하 저장소 [JunaPark831/shortcut-xai-experiments](https://github.com/JunaPark831/shortcut-xai-experiments) commit `b40f37e` 코드를 고치지 않고 5070에서 돌림(CHUNK=128만 줌). 코드는 그 저장소에 있어서 여기엔 결과만 넣음.

- `depth`, `cues`: 12/8 16:25 ~ 20:34. 학습 78개, 평가 78개, 설명 지도 2개 모델.
- `fixcues`: 12/8 23:31 ~ 12/9 01:59. DFR, Group DRO, JTT를 세 단서에 붙임.

| 위치 | 내용 |
|---|---|
| `a_share/results/runs.csv` | 모델 150개 한 줄씩. 문서의 follow는 `follow_excess` 열 |
| `a_share/results/groups.csv` | 조건별 seed 3개 평균과 95% CI (`_ci` 열) |
| `a_share/results/attrib.csv` | 모델 × 설명 방법별 점수 (rho, share, del_auc 등) |
| `a_share/runs/*/` | 모델별 config, 학습 로그, done 표시 (json) |
| `a_share/logs/` | 실행 로그 (`run.log` = depth·cues, `run_fixcues.log` = fixcues, `smoke*` = 축소판 점검) |
| `a_share/figures/` | 06 문서 그림 2장과 그린 코드 |

## 저장소에 없는 것

- 모델별 test logits·설명 지도 npz 중 A 몫 것(1.45GB)은 용량 때문에 [Releases](../../releases)에 `a_share_runs_npz.tar`로 올림. 풀면 `runs/<모델>/test_logits.npz`, `attrib.npz`가 나옴. `a_share/` 안에서 풀면 json이랑 같은 폴더에 들어감.
- 체크포인트(`*.pt`, 본 실험 쪽 1.8GB, A 몫 3.9GB)는 안 올림. 필요하면 말해 주면 따로 줌. 다시 학습해도 나옴.
- CIFAR-10 원본(`data/`)은 README_main_experiment.md의 주소에서 받으면 됨.
