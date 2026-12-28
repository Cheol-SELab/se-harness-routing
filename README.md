# SE Harness Routing

**시스템공학 작업을 위한 기능별 LLM 실행·검증 및 비용 분석 시스템**

Offline research artifact for task-specific LLM routing, verification and cost analysis.
The Python standard library is sufficient. No API key or language server is required for the paper calculations.

## 논문 수치 확인

저장소 루트에서 Python 3.11로 실행한다. 결과는 표준 출력에 JSON으로 표시된다. 첫 명령으로 기본 분석을 확인하고 두 번째 명령으로 하네스 비교를 포함한 전체 공개 범위를 계산한다.

```sh
python -B reproduce.py
python -B reproduce.py --heavy
python -B -m unittest discover -p "test_*.py"
```

| 논문 위치 | 출력 키 | 확인할 내용 |
|---|---|---|
| 5.1절 | `camera` | 카메라 과업에서 첫 시도와 재시도에 각각 0.00207820, 0.00558000 USD 지출 |
| 5.2절 | `accounting` | 80개 과업 실행, 총 101회 시도. 마지막 시도만 합산하면 0.047389 USD(7.8%) 누락 |
| 5.2절 | `accounting.matching_choices` | 보존한 초기 상태와 그 키로 추정한 후보군에서 선택 101건 일치 |
| 5.4절 | `replay` | `--heavy` 사용. 수정 v3와 v4 각각에서 비제한 선택과 최선 고정 하네스의 평균 해결당 비용 일치 |
| 5.5절 | `comparison`, `initial_selection` | P1 39/40건, P2 40/40건 해결. P1 평균 해결당 비용이 8.58% 낮게 관측됨. 초기 선택 민감도 9개 조건 |
| 5.6절 | `linked` | A·B·C 계열별 첫 통과까지의 가상 지출과 통과율. A 계열에서 세 번 모두 미통과한 과업 11개 |

원래 모델 호출과 외부 검증을 다시 수행하지 않는다. 논문의 모든 표를 재생성하는 패키지는 아니다. 과거 요청과 실행 파일의 동일성은 확인할 수 없다. 반복별 비용 범위가 겹치고 모델, 하네스, 재작업 비용이 함께 달라져 비용 우위를 확정할 수 없다. 독립 전문가 판정과 최종 정답 승인은 남아 있다.

## 실행기 살펴보기

```sh
python -B runner.py --tasks tasks/sample-tasks.jsonl --adapter mock --seed 1 --output results/demo-001
```

매번 새 출력 경로를 지정한다. 예제는 모의 실행이며 위 논문 수치와 무관하다. 실제 모델 어댑터는 과거 연구 설정이다. 사용 시 외부로 입력이 전송되고 요금이 발생할 수 있다. **신뢰하지 않는 과업이나 생성 코드를 실행하지 않는다.** 명령형 검증기와 코드 시험은 외부 명령이나 Python 코드를 실행하며 격리 기능을 제공하지 않는다.

[설계 및 데이터 설명](DESIGN.md)에서 계산식, 재현 조건과 제외 자료를 확인할 수 있다.

## License

[MIT License](LICENSE) · Copyright (c) 2026 Cheol-SELab
