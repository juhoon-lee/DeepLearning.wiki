## GRU

LSTM과의 차이점

- LSTM은 Forgot Gate, Input Gate, Output Gate가 있는데 GRU는 Fotgot+Input Gate가 UPdate Gate가 되었고
  Output Gate는 없어지고 Reset Gate로 생겨났다.
- LSTM의 Cell State(Ct)와 Hidden State(Ht)가 합쳐져 GRU는 Ht로 사용
- LSTM보다 가중치의 수가 적어 학습이 빠르다(실제로는 비슷하다는데 테스트 필요)
- reset gate 를 모두 1, update gate를 모두 0으로 설정한다면, 모델은 Vanilla RNN과 같아짐
- LSTM과 비슷하지만 적은 데이터셋에 대해 효과적이다.

GRU의 게이트

- 과거 정보를 얼마나 잊을 것인가: r(t)
- 잊은 과거 정보를 얼마나 사용할 것인가: 1-z
- r(t)는 바로 사용되는 것이 아닌 update gate에서 다시 사용된다.
- 모든 r이 1이고 z가 0이면 그냥 RNN과 같다.

기타

- 적절한 인자 수(하이퍼 파라미터)는 시행착오를 통해 얻는게 가장 정확하다.

### Multi Step(이후 시간을 계속 예측하는 방법)

1. 예상값을 다시 Predition에 넣으며 반복 1,2,3 의 예상으로 4를 구함 -> 2,3,4의 예상으로 5를 구함 반복
2. 처음부터 모델이 미래의 데이터 여러개를 예측하도록 구현(예시: 약 50개의 타임스텝 값으로 10개를 예측하도록 구현)

---

### 사용하지 않았지만 추후 적용 가능한 것

순환 드롭아웃

```Python
model.add(
  layers.GRU(
    32,
    dropout = 0.2,
    recurrent_dropout = 0.2,
    input_shape = ( None, float_data.shape[-1] )
  )
)
```

이상치 제거 [참조](https://lsjsj92.tistory.com/556)
<img width="1180" alt="이상치 제거 IQR" src="https://user-images.githubusercontent.com/86254784/210303984-da033498-2744-4615-b14e-59e299f4477c.png">
