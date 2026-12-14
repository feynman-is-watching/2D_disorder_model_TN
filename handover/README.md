# 인계 명세 — 준비 단계와 첫 묶음 (2026-12-10)

이 폴더는 계산을 맡아 돌려 줄 사람을 위한 것이다. 할 일은 두 단계다.

| 단계 | 하는 일 | 계산량 | 끝나면 돌려줄 것 |
|---|---|---|---|
| 0. 준비 | 환경을 만들고, 테스트를 돌리고, 이미 계산해 둔 실행 12건을 다시 돌려 같은 값이 나오는지 본다 | 약 2–3 코어·시간 | 비교 표, 실행 시간과 메모리 표, 환경 기록 |
| 1. 첫 묶음 | 4×4 격자의 실행 550건 | 약 100 코어·시간(다른 기계에서 잰 값) | 결과 폴더 전체(약 0.1 GB) |

단계 0의 비교가 통과하기 전에는 단계 1을 시작하지 않는다. 단계 1이 끝나면 더 큰 격자의 묶음이 이어진다(작업 목록은 그때 준다).

## 1. 무엇을 계산하나

정사각 격자 위에 놓인 양자 스핀들의 시간 진화를 텐서망(PEPS)이라는 근사 방법으로 계산한다.
격자 한가운데의 이웃한 두 스핀을 얽힌 상태(Bell 쌍)로 준비하고, 시간이 지난 뒤 그 두 스핀의 상태를 읽는다.

실행 하나는 다음 다섯 가지로 정해진다.

- **L**: 격자의 한 변(4이면 4×4 = 스핀 16개).
- **BELL**: `Phi+`이면 Bell 쌍을 심은 실행, `none`이면 심지 않은 대조 실행.
- **ETA**: 스핀마다 무작위로 걸리는 장의 세기(1, 2, 4, 8, 16).
- **R**: 무작위 배치의 번호. 같은 번호는 언제나 같은 배치다(프로그램이 번호에서 배치를 만든다). 이 번호를 바꿔 가며 많이 돌려 통계를 얻는 것이 이 묶음의 목적이다.
- **TMAX**: 어느 시각까지 진화시키는가. **DENSE**: 1이면 점검용 값을 함께 저장한다(4×4에서만).

작업 목록 파일의 한 줄이 실행 하나다: `L BELL ETA R TMAX DENSE` (예: `4 Phi+ 8 37 10 1`).

## 2. 받는 것

```
pyproject.toml, src/, scripts/, tests/      계산 코드와 테스트 (고치지 않는다)
handover/README.md                          이 문서
handover/requirements.txt                   패키지 버전 목록 (이 버전 그대로 설치한다)
handover/run_batch.sh                       작업 목록을 여러 개씩 돌리는 스크립트
handover/check_env.py                       환경과 코드가 기준과 같은지 확인
handover/compare_reference.py               다시 돌린 기준 실행을 저장된 값과 비교
handover/check_batch.py                     끝난 묶음의 점검과 파일 목록(MANIFEST.csv)
handover/reference_jobs.txt, reference/     기준 실행 12건의 작업 목록과 저장된 결과
handover/batch1_jobs.txt                    첫 묶음 550건의 작업 목록
handover/code_md5.txt, reference_md5.txt    코드와 기준 결과의 체크섬
```

자료 파일은 따로 필요 없다. 실행은 입력 파일을 읽지 않는다.

## 3. 지켜야 할 것

1. **코드, 옵션, 작업 목록을 바꾸지 않는다.** 고쳐야 할 것 같으면 먼저 묻는다. 코드가 달라지면 `run_batch.sh`가 시작하지 않는다.
2. **패키지는 `requirements.txt`의 버전 그대로** 설치한다. 최신 버전으로 올리지 않는다.
3. **실행 하나에 스레드 하나.** `run_batch.sh`가 그렇게 설정한다. 동시에 돌리는 수(NPROC)는 쓸 수 있는 코어 수 이하, 그리고 메모리가 실행 하나에 4 GiB씩 돌아가는 만큼만.
4. **실패하거나 끊긴 실행의 기록을 지우지 않는다.** 다시 돌릴 때는 같은 명령을 한 번 더 실행한다. 끝난 실행은 건너뛰고, 끝나지 못한 실행이 남긴 기록과 파일은 `logs/runs/` 안에 `…attempt…`, `…partial…`라는 이름으로 남는다. 같은 실행이 두 번 실패하면 멈추고 알린다.
5. **결과 파일을 열어 고치거나 이름을 바꾸거나 골라내지 않는다.** 값이 이상해 보이는 실행도 빼지 않는다. 모두 돌려준다.
6. 결과에 `NaN`이 들어 있을 수 있다("정의되지 않은 읽기"). 가끔 생기는 정상적인 경우다. `check_batch.py`가 개수를 세어 적는다. 그 때문에 다시 돌리지 않는다.
7. 로그인 노드에서 계산을 돌리지 않는다(클러스터의 규칙을 따른다).

## 4. 단계 0 — 준비

### 4.1 환경

묶음을 풀고 그 폴더에서(conda를 쓰는 경우의 예; 클러스터의 방식에 맞춘다):

```bash
conda create -n tn-ent python=3.12        # 기준 실행은 3.12.16에서 계산했다
conda activate tn-ent
pip install -r handover/requirements.txt
pip install -e . --no-deps
python handover/check_env.py
```

마지막 줄이 `OK: environment and code are the reference ones`로 끝나야 한다. GPU용 패키지는 필요 없다.

- `requirements.txt`에는 코드와 테스트가 직접 쓰는 패키지 17개만 버전을 적었다. 나머지(그 패키지들이 끌어오는 것)는 pip이 고른다.
- 17개 모두 Linux(x86_64)·Python 3.12용 설치 파일이 공개 저장소(PyPI)에 있다(2026-12-10에 확인). 다만 운영체제의 glibc가 2.27 이상이어야 한다(`ldd --version`으로 확인; RHEL·Rocky 8 이상, Ubuntu 18.04 이상이면 된다). 그보다 오래된 시스템이거나 pip이 소스에서 빌드하려 들면 멈추고 알린다.
- 계산 노드에서 인터넷이 안 되면 로그인 노드에서 환경을 만든다. 로그인 노드에서도 안 되면 알린다.
- 버전 하나라도 맞출 수 없으면 다른 버전으로 진행하지 말고 알린다.
- 이 절차(새 conda 환경 + pip)는 Linux 서버(Ubuntu, glibc 2.39)에서 그대로 해 봤다. 설치는 1분 안쪽이었고 환경의 크기는 약 1 GB였다.

### 4.2 테스트

```bash
export OMP_NUM_THREADS=1
python -m pytest -q
```

기대하는 결과: **144개 통과, 2개 건너뜀**(건너뛰는 둘은 여기 없는 자료 파일과 GPU가 필요한 테스트다). 노트북에서 약 3분, 서버에서 약 4분 반 걸렸다. 경고(warning)는 무시해도 된다. 실패가 하나라도 있으면 멈추고 출력 전체를 보낸다.

### 4.3 기준 실행 12건을 다시 돌려 비교

계산 노드에서(스케줄러를 쓰는 법은 6절; 끝의 12는 동시에 돌리는 수이고, 코어가 그보다 적으면 그 수로 줄인다):

```bash
bash handover/run_batch.sh handover/reference_jobs.txt out/reference 12
python handover/compare_reference.py out/reference
python handover/check_batch.py handover/reference_jobs.txt out/reference
```

- 12건은 4×4의 열 건(세기 다섯 × Bell 쌍 있음·없음, 배치 0번)과 6×6, 16×16 한 건씩이다. 다른 기계에서 이미 계산해 둔 결과가 `handover/reference/`에 있다.
- `compare_reference.py`의 마지막 줄이 **`PASS`**여야 한다. 프로세서가 다른 두 기계 사이에서 이 12건을 견줬을 때 가장 큰 차이는 1e-12보다 작았고, 통과 기준은 1e-9다. 반복 횟수 같은 부수 기록이 다르면 표에 적히기만 하고 통과 여부에는 들지 않는다.
- **`FAIL`이면 단계 1을 시작하지 않는다.** `out/reference/reference_compare.csv`와 `out/reference/logs/env.txt`를 보낸다.
- `check_batch.py`가 마지막에 실행 종류별 시간과 최대 메모리를 찍는다. 이것이 이 클러스터의 견적이 된다. 참고로 다른 기계에서 잰 값은 아래와 같다.

| 실행 | 코어 32개짜리 서버에서 30건 동시 | 노트북에서 3건 동시 | 최대 메모리 |
|---|---|---|---|
| 4×4 (TMAX 10, DENSE 1) | 11.5분 | 6.2분 | 1.5–2.9 GiB |
| 6×6 (TMAX 4) | 9.1분 | 5.8분 | 0.8 GiB 이하 |
| 16×16 (TMAX 4) | 24.9분 | 14.1분 | 1.3 GiB 이하 |

같은 서버에서 이 12건을 한꺼번에(12건 동시) 돌리면 약 20분에 끝났다(가장 긴 것이 16×16).

실행을 시작하고 첫 몇 분은 진행 표시가 느리다(계산 순서를 찾는 단계). 정상이다.

### 4.4 단계 0에서 돌려줄 것

- `out/reference/` 폴더 전체(결과, `logs/`, `reference_compare.csv`, `MANIFEST.csv`).
- 테스트의 마지막 줄(몇 개 통과, 몇 개 건너뜀).
- 클러스터에 대한 메모: 노드의 코어 수와 메모리, 한 번에 쓸 수 있는 노드 수와 시간 한도, 12건을 몇 건씩 동시에 돌렸는지.

## 5. 단계 1 — 첫 묶음 (4×4, 550건)

단계 0의 비교가 `PASS`이고, 시작해도 된다는 답을 받은 뒤에 한다.

```bash
bash handover/run_batch.sh handover/batch1_jobs.txt out/batch1 NPROC
python handover/check_batch.py handover/batch1_jobs.txt out/batch1
```

- 내용: 4×4 격자, 세기 1, 2, 4, 8, 16. Bell 쌍을 심은 실행은 배치 10–99번(450건), 대조 실행은 배치 10–29번(100건).
- 계산량: 실행 하나가 위 표의 4×4 줄과 같다. 550건이면 다른 기계의 값으로 약 100 코어·시간이다(30건씩 동시에 돌리면 약 3.5시간). 이 클러스터의 값은 단계 0에서 잰 것으로 다시 어림한다.
- 메모리: 실행 하나에 4 GiB로 잡는다(잰 최댓값은 2.9 GiB). 디스크: 결과는 실행 하나에 약 0.2 MB, 모두 약 0.1 GB.
- 중간에 끊겨도 된다. 같은 명령을 다시 실행하면 끝난 실행은 건너뛴다. 여러 작업으로 나눠 돌려도 되지만, **같은 실행을 두 곳에서 동시에 돌리지 않도록** 작업 목록을 겹치지 않게 나눈다(6절).
- `check_batch.py`의 마지막 줄이 `ALL JOBS PRESENT AND CHECKED`이면 끝이다. `PROBLEMS`가 나오면 그 목록을 보낸다.

### 돌려줄 것

`out/batch1/` 폴더 전체: 결과 파일(`L4_.../eta*_r*.npz`, `.json`), `logs/`(실행별 기록, `run.log`, `env.txt`), `MANIFEST.csv`. 옮기는 방법은 따로 정한다. 옮긴 뒤 받는 쪽에서 `MANIFEST.csv`의 md5로 파일을 대조하고, 일부 실행을 다시 돌려 값을 견준다.

## 6. 스케줄러에서 돌리기 (예시 — 클러스터에 맞게 고친다)

`run_batch.sh`는 스케줄러를 모른다. 한 노드 안에서 NPROC건씩 돌릴 뿐이다. 아래는 SLURM의 예이고, 큐 이름·시간·메모리는 클러스터에 맞춘다.

**(가) 노드 하나를 통째로 받아 돌리기**

```bash
#!/bin/bash
#SBATCH --job-name=b1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32        # 노드의 코어 수
#SBATCH --mem=120G                # 4 GiB × 동시 실행 수 이상
#SBATCH --time=12:00:00
source activate tn-ent            # 환경을 켜는 방법은 클러스터에 맞게
cd /path/to/bundle
bash handover/run_batch.sh handover/batch1_jobs.txt out/batch1 30
```

시간 한도에 걸려 끊기면 같은 작업을 다시 제출한다(끝난 실행은 건너뛴다).

**(나) 노드 여러 개에 나눠 돌리기**

작업 목록을 겹치지 않게 나눈 뒤(예: `split -l 140 handover/batch1_jobs.txt part_`), 조각마다 (가)의 작업을 하나씩 제출한다. 결과 폴더는 같은 `out/batch1`을 써도 된다. 다만 `run.log`의 줄이 섞이므로, 끝난 뒤 점검은 반드시 전체 목록으로 한다: `python handover/check_batch.py handover/batch1_jobs.txt out/batch1`.

## 7. 문제가 생기면

| 증상 | 할 일 |
|---|---|
| `check_env.py`가 `NOT OK` | 출력에 적힌 패키지나 파일이 기준과 다르다. 버전을 맞추거나 묶음을 다시 푼다. 그래도 안 되면 출력을 보낸다 |
| 테스트 실패 | 멈추고 출력 전체를 보낸다 |
| `compare_reference.py`가 `FAIL` | 단계 1을 시작하지 않는다. `reference_compare.csv`와 `logs/env.txt`를 보낸다 |
| 실행이 죽는다(`run.log`에 `rc=137` 등) | 대개 메모리 부족이다. 동시 실행 수를 줄여 같은 명령을 다시 실행한다. 같은 실행이 두 번 죽으면 멈추고 알린다 |
| 실행이 예상보다 몇 배 느리다 | 동시 실행 수가 코어 수를 넘지 않았는지, 다른 작업과 노드를 나눠 쓰고 있지 않은지 본다. 잰 값을 알려 준다 |
| 결과에 `NaN`이 있다 | 정상일 수 있다(3절의 6). 그대로 둔다 |
| 무엇을 해야 할지 모르겠다 | 추측해서 고치지 말고 묻는다 |

## 8. 하지 않는 것

- 결과의 해석, 그림, 통계. 돌려받은 뒤 이쪽에서 한다.
- 작업 목록에 없는 실행(다른 격자, 다른 세기, 다른 옵션).
- 코드의 최적화나 수정.
