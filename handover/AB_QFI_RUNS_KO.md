# AB local QFI 후처리와 서버 검산

이미 저장한 4×4 복소 축약 밀도행렬만 사용한다. 기존 entropy, correlation 결과와 같은 (L, η, r, t, method)로 대응시킬 수 있다. 추가 PEPS 시간 진화, BP 계산, LCE 축약은 없다. quimb를 import하지 않으므로 서버 main의 quimb 1.15.0 대응, 중복 loop 제거, squeeze 및 축약 경로 수정은 그대로 유지된다.

## 설치

저장소 루트에 압축 파일 안의 scripts, tests, handover 경로를 유지해서 QFI 파일만 추가한다. 이전 버전의 magnetization.py 또는 계산 runner를 덮어쓰지 않는다. GitHub에 올릴 파일은 이 패키지의 7개 파일뿐이다. 원본 데이터, 분석 결과와 가상환경은 포함하지 않는다. 이미 같은 경로에 QFI 파일을 수정해 둔 경우 먼저 diff를 확인한다.

## Git에 있는 run1 재현

서버에서 저장소 루트 기준으로 실행한다. 아래는 Bash 명령이다. 로컬에 결과 커밋이 있어야 하며 작업 브랜치를 바꿀 필요가 없다. 계산에 NumPy가 필요하고 그림에는 Matplotlib이 추가로 필요하다.

~~~bash
cd "$HOME/2D_disorder_model_TN"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="$HOME/miniforge3/envs/tn-ent/bin/python"
PLOT="$HOME/miniforge3/envs/plot/bin/python"
"$PY" -m unittest discover -s tests -p 'test_ab_qfi*.py' -v
REF=c2ae6186812c56b8982c6ae0fff1a5658baa79fd
OUT=out/qfi_run1
"$PY" scripts/qfi_runs.py --run1-ref "$REF" --out "$OUT" --strict &&
"$PY" scripts/check_qfi_handover.py --run1-ref "$REF" --out "$OUT" &&
"$PLOT" scripts/plot_qfi_runs.py "$OUT"
~~~

로컬에 결과 폴더를 따로 확보한 경우 위 두 명령에서 각각 --run1-ref "$REF"를 --run1 /path/to/out/run1 으로 바꾼다. 기존 출력 폴더에는 집계를 시작하지 않는다. 다시 실행할 때는 새 OUT을 고른다. 검산과 그림은 지정한 분석 폴더 안에 각자의 결과물을 갱신한다.

## 서버 디스크의 run2 검산

위와 같은 환경에서 실행한다. run1과 r=10–14가 겹치므로 두 run을 합산하지 않는다. run2에는 16×16이 없다.

~~~bash
OUT=out/qfi_run2
"$PY" scripts/qfi_runs.py --run2 out/run2/data --out "$OUT" --strict &&
"$PY" scripts/check_qfi_handover.py --run2 out/run2/data --out "$OUT" &&
"$PLOT" scripts/plot_qfi_runs.py "$OUT"
~~~

--strict는 인수인계 문서의 (L, engine, η, r) 목록을 검사한다. run1은 450개, run2는 150개다. 별도 부분 데이터는 --strict 없이 qfi_runs.py를 쓰고 원본 인수인계 전용 check_qfi_handover.py 단계는 생략한다. 같은 키의 중복, 한 L 안에서 물리 설정이 다른 경우, 같은 (L, engine) 내의 수치 설정이나 시각이 다른 경우는 중단한다. plot_qfi_runs.py의 기본 그림은 loop이며 --method bp, --method dense, --method exact도 지원한다. 시간축 Jt 표기는 이 프로젝트의 J=1 기준이다.

## 측정 정의

무펄스 N 시간 진화가 끝난 각 시각에 AB에만 exp(−i θ G)를 가하는 상황의 위상 θ에 대한 SLD QFI를 계산한다. 기저는 00, 01, 10, 11이고 G=(Z_A+Z_B)/2=diag(1,0,0,−1)이다. 순수 상태는 4 Var(G), Φ+는 4, 분리 가능한 두 스핀은 최대 2다. 위상을 초기 시각에 새긴 뒤 얼마나 기억하는지, 또는 시간 자체의 추정 정밀도를 이 결과로 판정할 수는 없다.

- F_A = mean_r F_Q(ρ_r,G). r을 구분하고 그에 맞는 측정을 선택할 수 있는 경우의 민감도다.
- F_B = F_Q(mean_r ρ_r,G). 각 준비에서 r이 다시 추출되고 그 정보를 쓰지 않는 경우의 혼합상태 민감도다. 한 장치의 미지 고정 disorder를 여러 번 반복하는 경우와는 구분해야 한다.
- 같은 유효 r만 사용하며 각 r은 동일한 가중치다. 행렬의 복소 위상까지 평균한다. 계산식은 2 Σ_ab (p_a−p_b)² |⟨a|G|b⟩|² / (p_a+p_b)이며 p_a+p_b > 1e−12인 항만 남긴다. F_B ≤ F_A ≤ 4를 허용오차 1e−9로 검사한다.
- 비유한 원소, 허용오차보다 큰 비에르미트성 또는 trace 오차, 최소 고윳값이 −rdm_tol 미만인 경우를 제외한다. 나머지는 에르미트화, trace 정규화, 미세한 음수 고윳값 제거 후 재정규화한다. rdm_tol 기본값은 1e−10이다. BP 미수렴은 bp와 loop에만 적용한다.
- run1의 rho_bp_t0는 BP 전용 초기 검산이다. loop의 첫 시각은 0.2다. ED는 PEPS의 실제 times와 오차 1e−8 미만인 시각만 쓴다. run2는 각 방법에 t=0이 포함된다. R과 E 펄스는 이번 집계 범위 밖이다.

## 결과 읽기

| 파일 | 내용 |
|---|---|
| summary.csv | L, η, 방법, t별 mean_qfi (F_A), qfi_of_mean_rho (F_B), gap, 유효 표본 수, F_A의 표본 표준오차 |
| by_realization.csv | 각 r의 QFI, 제외 사유, 원본 파일 경로 |
| states/*.npz | r, times, 표본별 qfi_AB, 평균 복소 mean_rho_AB, 두 QFI, 생성자와 규약 |
| ed_check.csv | 같은 유효 r과 t에서 PEPS−ED의 두 집계량 차이와 표본별 절대오차의 평균 |
| analysis.json, bp_initial.csv | 입력 설정 및 누락·제외 내역, run1의 BP 초기값 |
| handover_check.csv | 인수인계 7.4 표기 시각과 실제로 값이 일치한 시각 양쪽에서 재계산한 수치 |
| matched_pi_half.csv | Jt=π/2의 동일 표본 비교 및 ρ[00,11]의 평균 절댓값과 복소 평균의 절댓값 |

시각 배열에는 nπ/2가 추가돼 있다. 인수인계 7.4의 t=2,5,10 열은 run1의 r=10–14에서 각각 1.8,4.6,10의 값과 일치한다. 본 분석은 원본 times를 유지한다. 인덱스에 0.2를 곱해 시각을 추정하면 안 된다.

## Claude Code에 전달할 요청

> 저장소 루트에서 handover/AB_QFI_RUNS_KO.md를 읽고 서버 run2 검산을 실행해줘. 기존 main 수정과 원본 out/run2는 그대로 유지해줘. PEPS 재실행, checkout, commit, push는 하지 마. 새 결과 폴더를 사용하고, 테스트 통과 여부, NPZ 수, 제외 사유, handover_check.csv의 일치 수, L=4 η=16 loop의 실제 Jt=1.8, 2, 4.6, 5에서 두 QFI와 유효 r 수를 보고해줘. run1과 run2는 합치지 마. 실패하면 실행한 명령과 traceback을 알려줘.
