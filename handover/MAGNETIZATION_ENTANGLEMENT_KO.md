# Bell 스핀의 엔트로피와 거리별 connected correlation

이 묶음의 파일을 기존 저장소 루트 기준으로 같은 경로에 추가한다. 기존 `tnent` 환경과 `handover/requirements.txt`를 사용한다. 새 실행기는 기존 `run_peps_pulse.py`의 `N`(무펄스) 가지에 해당하는 Hamiltonian 부호, `Lattice.pair()`, site·bond disorder, seed 및 기본 시간 격자를 사용한다. 기본 격자는 $t=0$, 기존 $0.2$ 간격 및 $n\pi/2$ 출력 시각, 그리고 요청한 끝 시각을 포함한다. 기존 N 가지의 PEPS Trotter 분할을 맞추기 위해 기존 출력 시각의 중점도 진화 정지점으로 사용한다. `--dt-out`을 지정하면 균일한 출력 격자를 사용한다.

## 계산량

- `--anchor A`가 기본이다. `--anchor B`를 주면 $B|\mathrm{rest}$와 $B$ 중심의 상관을 계산한다. `S_j_rest_bits`는 선택한 스핀의 전체 Bloch 길이로 계산한다. `S_j_from_X_bits`는 Zeiher 방식에 대응하는 한 성분 비교값이다. 실제 종방향 장이 모든 site에서 0일 때 $X$ 반전 대칭에 의해 정확한 상태에서 두 값이 일치한다. 이 조건은 JSON의 `x_only_exact_by_symmetry`에 기록한다.
- `S_AB_rest_bits`는 $\rho_{AB}$의 네 고윳값에서 얻는 von Neumann 엔트로피다. Bell 쌍 초기값은 $S_j=1$ bit, $S_{AB}=0$ bit다. ED는 정확한 순수 상태, PEPS는 simple-update로 근사한 순수 상태다. BP 및 LCE는 그 PEPS의 국소 상태를 근사한다. `--rdm-tol`을 넘어 음의 고윳값이 있는 엔트로피는 NaN으로 기록하고, 최소 고윳값을 함께 저장한다.
- 거리 제곱 $d^2=(\Delta r)^2+(\Delta c)^2$별로 대표 site 하나를 고른다. 기본은 Bell 상대 스핀을 후보에서 제외하고 행이 증가하는 방향을 우선한다. 같은 거리 안에서는 열 변위 절댓값이 작은 방향, 양의 열 변위 순으로 고른다. `--include-partner`를 주면 거리 1에 Bell 상대 스핀을 넣는다. 4×4에서 $A=(1,1)$을 기준으로 가장 가까운 세 거리의 기본 상대 site는 $(2,1),(2,2),(3,1)$이다. `--shell-d2 1 2 4`는 이 세 거리만 계산하고, `--max-shells N`은 가까운 N개 거리만 계산한다. 둘을 생략하면 가능한 모든 거리에서 하나씩 계산한다.
- PPT의 $C_{ij}^{aa}=\langle\sigma_i^a\sigma_j^a\rangle-\langle\sigma_i^a\rangle\langle\sigma_j^a\rangle$를 `x,y,z` 순서로 저장한다. Pauli 단위이며 스핀 연산자 $S^a=\sigma^a/2$ 단위의 connected correlation이 필요하면 4로 나눈다. PPT의 `yy`는 마지막 차원의 인덱스 1이다.
- PEPS에서는 중앙 $AB$의 BP 및 LCE RDM으로 엔트로피를 구한다. 거리별 BP는 두 끝점과 그 사이의 수직 후 수평 최근접 경로를 함께 수축하며, 경계에는 BP 메시지를 넣는다. `--corr-padding 1`은 경로에 인접 site 한 층을 더 포함한다.
- 거리별 LCE는 **같은 경로 영역을 BP 기준 영역으로 둔 뒤**, 주변 generalized loop의 excitation과 multi-excitation 보정 계수를 합해 끝점 두 site의 RDM을 만든다. 중간 site의 물리 인덱스는 수축 중에 trace한다. 두 site의 곱과 각각의 자화도 모두 이 보정된 RDM에서 구한다. 결과는 `loop_corr_connected` 등으로 기록한다.

`--gloops`는 중앙 쌍의 loop-region 크기 cutoff다. 거리별 전체 영역의 cutoff는 격자 크기 내에서 `max(gloops, 경로 영역 site 수 + corr-loop-extra)`다. `--corr-loop-extra`의 기본값 2는 경로가 긴 경우에도 경로 옆 loop를 포함시킬 여유를 준다. 제출 전에 큰 격자의 실행 시간을 재려면 `--max-shells`로 가까운 거리 개수를 제한할 수 있다. `--gloops 0`은 중앙과 거리별 LCE를 모두 끈다. 선택된 보정 영역이 0개인 거리는 `loop_corr_terms=0`으로 표시되며, 이때 loop 결과는 경로 BP와 같다.

## 클러스터에서 실행

저장소 루트의 계산 노드 환경에서 실행한다. 제공한 Slurm 파일은 기존 목록의 `L BELL ETA R TMAX DENSE` 형식을 그대로 읽는다. `--array` 범위는 실제 목록에 맞추고, 큐와 메모리 제한은 클러스터에 맞게 지정한다.

```bash
sbatch --array=1-12%4 handover/run_magnetization_entanglement.slurm \
  handover/reference_jobs.txt out/magnetization_reference --anchor A
```

한 조건을 직접 실행하는 예다. `PYTHONPATH`는 저장소 루트 기준이다. `--dense`는 같은 PEPS를 상태 벡터로 수축하는 비교값을 추가한다. 별도의 `--engine exact`는 기존 exact Hamiltonian으로 ED를 계산한다. 두 옵션은 4×4 이하에서 지원한다.

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1

python scripts/run_magnetization_entanglement.py --L 4 --eta 0 --anchor A \
  --shell-d2 1 2 4 --tmax 0.2 --dt-out 0.05 --dense --out out/magnetization_check

python scripts/run_magnetization_entanglement.py --engine exact --L 4 --eta 0 --anchor A \
  --shell-d2 1 2 4 --tmax 0.2 --dt-out 0.05 --out out/magnetization_check
```

`--eta`는 종방향 장의 반폭이다. `--bond-W`는 기존 코드의 상대 폭이며 $J_{ij}=J(1+Wu_{ij})$를 사용한다. 결합의 절대 반폭은 $W_J=|J|W$다. `--J 1`이면 두 값이 같다. 출력의 `times`는 저장소의 $\hbar=1$ 시간이며, $Jt$를 그릴 때는 `times * J`를 사용한다.

## 출력과 점검

설정별 하위 경로에 realization당 NPZ와 JSON 한 쌍을 쓴다. 동일한 명령을 다시 실행하면 완성된 결과를 건너뛴다. 명시적으로 다시 계산하려면 `--overwrite`를 쓴다. 배열의 첫 축은 공통 `times`다.

| NPZ 키 | 의미 |
|---|---|
| `anchor_coord`, `target_coords`, `distance_squared`, `distance`, `axes` | 기준 좌표, 계산된 상대 좌표, 거리, 성분 순서 |
| `<방법>_magnetization_j`, `<방법>_bloch_length_j` | 기준 스핀의 자화와 Bloch 길이 |
| `<방법>_S_j_rest_bits`, `<방법>_S_j_from_X_bits`, `<방법>_S_AB_rest_bits` | 세 엔트로피 시계열 |
| `<방법>_corr_connected` | `(시각, 거리, 성분)`의 connected correlation |
| `<방법>_corr_raw`, `<방법>_corr_m_anchor`, `<방법>_corr_m_target` | 같은 수축에서 얻은 곱의 기댓값과 두 site의 자화 |
| `<방법>_rho_AB`, `<방법>_min_eig_rho_AB`, `<방법>_corr_min_eig` | 중앙 RDM과 수치 진단 |
| `corr_loop_max_sites`, `loop_corr_terms` | 각 거리에서 적용한 LCE 전체 영역 크기 제한과 보정 영역 수 |

방법은 `exact`, `dense`, `bp`, `loop`다. JSON의 `corr_cluster_sites`는 거리별 BP 경로를 기존 격자의 0-based site 번호로 기록한다. Disorder 평균이 필요하면 각 NPZ에서 계산이 끝난 엔트로피 및 connected correlation을 realization마다 읽어 평균한다. 거리별 LCE가 추가된 `format_version=2`는 이전 BP-only 결과와 다른 하위 폴더에 기록되므로 같은 명령을 다시 제출해 보정 결과를 얻을 수 있다.

```bash
PYTHONPATH=src python -m unittest discover -s tests -p test_magnetization_entanglement.py -q
```
