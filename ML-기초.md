<details>
<summary><h3>엔트로피란</h3></summary>

![image](https://github.com/user-attachments/assets/074c7f26-6398-49b5-9fb3-8ea332f696c8)

</details>

<details>
<summary><h3>크로스엔트로피</h3></summary>

</details>

<details>
<summary><h3>Bias-Variance Tradeoff란</h3></summary>
✅ 핵심 개념 요약 (면접용 답변 예시)
"Bias는 모델이 얼마나 정답에서 벗어나는지를, Variance는 학습 데이터에 얼마나 민감하게 반응하는지를 나타냅니다. Bias가 높으면 모델이 단순해서 학습 데이터를 잘 설명하지 못하고, Variance가 높으면 모델이 너무 복잡해서 학습 데이터에는 잘 맞지만 새로운 데이터에 일반화가 잘 되지 않습니다. 둘 사이의 균형을 잡는 것이 모델 성능을 높이는 핵심입니다."

📌 좀 더 구체적으로 나눠서 설명하면:
1. Bias (편향)
모델의 예측값이 실제값과 얼마나 차이나는지를 나타냅니다.

높은 Bias: 모델이 지나치게 단순하여 데이터의 패턴을 잘 학습하지 못함 → 언더피팅(Underfitting) 발생

예: 선형 모델로 복잡한 비선형 패턴을 학습하려 할 때

2. Variance (분산)
학습 데이터에 대한 민감도 → 데이터가 조금만 바뀌어도 예측이 크게 달라짐

높은 Variance: 모델이 너무 복잡해 학습 데이터의 노이즈까지 과도하게 학습 → 오버피팅(Overfitting)

예: 너무 깊은 Decision Tree나 복잡한 신경망을 작은 데이터셋에 적용할 때

3. Bias-Variance Trade-off
일반화 성능을 위해선 두 개를 잘 균형 있게 조절해야 함

모델이 너무 단순하면 Bias ↑, 너무 복잡하면 Variance ↑

이 균형을 맞추기 위해 정규화(regularization), 교차검증, 앙상블, 적절한 모델 선택 등을 활용

💬 실제 면접에서 말하는 방식 예시
"Bias는 모델이 얼마나 정답에서 벗어나는지를, Variance는 예측 결과가 데이터 샘플마다 얼마나 변동성이 큰지를 나타냅니다. 일반적으로 모델을 단순하게 만들면 Bias는 커지고 Variance는 줄어들고, 반대로 복잡하게 만들면 Bias는 줄고 Variance가 커지기 때문에 이 둘 사이의 균형을 맞추는 것이 중요합니다. 저는 이 개념을 기반으로, 모델 복잡도 조정이나 정규화, 교차검증 등을 통해 최적의 일반화 성능을 달성하려 노력합니다."
</details>

<details>
<summary><h3>모수 추정 방법2가지</h3></summary>
"모수추정이란 모집단의 분포를 가정하고, 그 분포를 설명하는 모수를 표본 데이터를 바탕으로 추정하는 과정입니다. 대표적인 방법은 최대우도추정(MLE)과 베이지안 추정입니다."

![image](https://github.com/user-attachments/assets/26cc41d1-b235-472f-bc2f-dfd758321765)

![image](https://github.com/user-attachments/assets/99632b2f-8744-4b40-bfc3-687cde615d41)

![image](https://github.com/user-attachments/assets/4e8990d6-e843-46e9-bd59-7bfb5b691705)

![image](https://github.com/user-attachments/assets/7003d1fe-fc4f-4f65-a849-96bc5b8e5bf5)

![image](https://github.com/user-attachments/assets/769353ad-bb36-4e74-ad53-fb3c044b245d)


</details>

<details>
<summary><h3>batchNorm에대해서 설명해주세요</h3></summary>
“Batch Normalization은 학습 도중 각 층의 입력 분포가 너무 많이 바뀌지 않도록, 중간 결과를 정규화(Normalization)해서 학습을 안정화하고 속도를 높이는 기법입니다.”
📌 왜 필요한가? (문제점: Internal Covariate Shift)
딥러닝에서는 층이 많아지면, 앞 층의 출력이 계속 바뀌면서 뒷 층의 입력 분포도 계속 변함

이걸 Internal Covariate Shift라고 부르며, 학습을 느리게 하고 불안정하게 만들어요. “Internal Covariate Shift는 신경망의 앞 층이 업데이트되면서 출력 분포가 계속 바뀌고, 그게 뒷 층의 입력으로 들어가기 때문에 학습이 불안정해지는 현상입니다. Batch Normalization은 이 문제를 해결하기 위해 각 층의 출력을 정규화하여 입력 분포를 일정하게 유지함으로써 학습 속도와 안정성을 개선합니다.”

해결책: 각 층의 입력 분포를 일정하게 유지하자 → BatchNorm 등장

![image](https://github.com/user-attachments/assets/5485b396-cfc9-4d71-8cc0-c4e7a6beda02)

📌 BatchNorm의 Train/Test에서의 차이에 대해 설명해 주세요.
Train 시:

- 미니배치의 평균과 분산으로 정규화

- 이동 평균(Moving Average)을 업데이트

Test 시:

- 전체 학습 데이터에서 축적된 이동 평균을 사용

- 미니배치에 따라 값이 달라지지 않도록 고정된 통계값 사용


</details>

<details>
<summary><h3>CNN과 ViT의 장단점에 대해서 설명해 주세요.</h3></summary>

<html>
<body>
<!--StartFragment-->

|기준 | CNN (Convolutional Neural Network) | ViT (Vision Transformer)|
|-- | -- | --|
|장점 | 국소 패턴 인식에 강함, 연산 효율적 | 전역 정보 처리, 확장성 높음|
|단점 | 전역 정보 파악 어려움 | 데이터량 많아야 성능 발휘|
|기본 연산 | 컨볼루션 | 자가-어텐션 (Self-Attention)|
|inductive bias (사전 지식) | 강함 (지역성, 평행 이동 불변 등) | 약함 (데이터로 학습함)|
|데이터 필요량 | 적게 필요 (편향 덕분에) | 많아야 함 (사전 지식이 없어서)|
|학습 데이터 요구 | 적은 편 | 많은 편|
|위치 인코딩 | 필요 없음 | 필요함|

<!--EndFragment-->
</body>
</html>


<details>
<summary><h3>lora?</h3></summary>

![image](https://github.com/user-attachments/assets/d3ce236c-5179-4343-bc37-9654b2f8656c)

🧩 1. r: Low Rank 차원 수 (rank)
🔍 정의:
r은 LoRA에서 학습하는 두 행렬 A, B의 중간 차원으로, ΔW = B @ A의 rank를 결정합니다.

💡 쉽게 말하면:
r이 작을수록 학습 파라미터 수가 작아져서 메모리 효율이 좋고 빠름

하지만 r이 너무 작으면 모델이 충분한 표현력을 못 가져서 성능이 떨어질 수 있음

![image](https://github.com/user-attachments/assets/19b181ff-16f5-4ea7-ad23-472464af5955)

![image](https://github.com/user-attachments/assets/707b26e1-430e-4601-932c-04b40cceb568)


</details>

<details>
<summary><h3>DP와 DDP의 차이</h3></summary>

![image](https://github.com/user-attachments/assets/b13ed5af-5da3-48ba-8754-09b9aa52a0af)


</details>

<details>
<summary><h3>질문</h3></summary>
</details>
<details>
<summary><h3>질문</h3></summary>
</details>
<details>
<summary><h3>질문</h3></summary>
</details>
<details>
<summary><h3>질문</h3></summary>
</details>