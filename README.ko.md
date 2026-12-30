# model-dev-template

[English](README.md)

머신러닝 모델 개발을 위한 작고 특정 벤더에 묶이지 않는 뼈대입니다. 프로젝트마다
반복해서 만들게 되는 부분, 즉 설정 파일 하나, 데이터 소스 인터페이스, 모델
레지스트리, 학습 루프, 평가, 체크포인트, 결과 저장소를 담았습니다.

```mermaid
flowchart LR
    S[설정] --> D[데이터 소스]
    S --> M[모델]
    D --> T[변환]
    T --> TR[학습기]
    M --> TR
    TR --> E[평가]
    TR --> C[체크포인트]
    E --> R[결과 저장소]
```

## 범위

완성된 애플리케이션이 아니라 템플릿입니다.

* 데이터, 학습된 가중치, 프로젝트 고유 모델은 들어 있지 않습니다. 모델은
  자리표시자 하나뿐이고, 동작하는 데이터 소스는 무작위 배열 생성기뿐입니다.
* 외부 시스템 커넥터와 접속 설정은 들어 있지 않습니다. 실제 데이터 저장소에서
  읽거나 결과를 다른 곳에 쓰는 부분은 이 템플릿을 쓰는 프로젝트에서 구현합니다.

## 빠른 시작

Python 3.10 이상이 필요합니다. 이 저장소를 클론한 뒤 저장소 루트에서 실행합니다.

```bash
pip install -e ".[dev]"
modeldev train --settings configs/settings.example.yaml
```

```text
model       placeholder
train loss  0.6744 -> 0.4968
eval mse    0.4640
eval mae    0.5552
checkpoint  outputs/model.pt
```

저장된 체크포인트를 다시 평가하려면 다음과 같이 실행합니다.

```bash
modeldev evaluate --settings configs/settings.example.yaml --checkpoint outputs/model.pt
```

## 구조

```text
├── configs/settings.example.yaml   예제 설정 (자리표시자만 포함)
├── src/modeldev/
│   ├── settings.py                 설정 타입, ${ENV} 치환
│   ├── registry.py                 이름으로 구성 요소 찾기
│   ├── data/                       DataSource 인터페이스, 무작위 소스
│   ├── transforms.py               입력 변환
│   ├── models/                     모델 레지스트리, 자리표시자 모델
│   ├── trainer.py                  학습 루프
│   ├── evaluation.py               예측과 지표
│   ├── checkpoints.py              가중치 저장·불러오기
│   ├── stores.py                   결과 저장소 (로컬 파일)
│   ├── workflow.py                 학습·평가 전체 흐름
│   └── cli.py                      modeldev 명령
└── tests/
```

## 설정

`configs/settings.example.yaml`을 `configs/settings.yaml`로 복사해 사용합니다
(git에서 제외됨).

| 섹션 | 용도 |
| --- | --- |
| `data` | 데이터 소스, 샘플 형태, 변환 |
| `model` | 등록된 모델 이름과 생성자 파라미터 |
| `training` | 에폭, 배치 크기, 학습률, 손실, 시드, 디바이스 |
| `output` | 출력 디렉터리, 결과 저장소, 지표 |

이 파일에는 실행 파라미터만 둡니다. 모든 문자열에 `${NAME}` 또는
`${NAME:-기본값}`을 쓸 수 있고, 파일을 읽을 때 환경 변수 값으로 바뀝니다.

## 확장

모든 구성 요소는 설정 파일에 적은 이름으로 찾습니다.

```python
from torch import nn
from modeldev.models import MODELS


@MODELS.register("my-model")
class MyModel(nn.Module):
    def __init__(self, input_shape, output_shape, **params): ...
    def forward(self, inputs): ...
```

| 추가 대상 | 등록 위치 | 인터페이스 |
| --- | --- | --- |
| 모델 | `modeldev.models.MODELS` | `nn.Module(input_shape, output_shape, **params)` |
| 데이터 소스 | `modeldev.data.SOURCES` | `load(split) -> (inputs, targets)` |
| 변환 | `modeldev.transforms.TRANSFORMS` | `fit(inputs)`, `apply(inputs)` |
| 손실 | `modeldev.trainer.LOSSES` | `torch` 손실 모듈 |
| 지표 | `modeldev.evaluation.METRICS` | `metric(predictions, targets) -> float` |
| 결과 저장소 | `modeldev.stores.STORES` | `save(name, record)` |

구성 요소를 등록하는 모듈은 사용하기 전에 임포트되어야 합니다. 예를 들어
`modeldev/models/__init__.py`에서 임포트합니다.

## 개발

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format .
```

## 보안

[SECURITY.md](SECURITY.md)를 참고하세요.

## 기여

[CONTRIBUTING.md](CONTRIBUTING.md)를 참고하세요.

## 라이선스

Apache License 2.0. [LICENSE](LICENSE)를 참고하세요.

## 사사

이 연구는 2026년도 정부(과학기술정보통신부)의 재원으로 정보통신기획평가원의
지원을 받아 수행된 연구임(No. RS-2024-00397615, 지능형 차량에 필요한 AI
프레임워크와 연동되는 SDV기반 자동차 SW플랫폼 기술개발).
