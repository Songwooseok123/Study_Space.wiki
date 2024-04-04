[논문링크] (https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=8681104)
### 요약
The first to investigate a deep learning approach for dynamic survival analysis with competing risks on longitudinal data
- Dynamic-DeepHit는 longitudinal data로부터 time-to-event distribution을 학습하여, dynamic한 survival prediction을 할 수 있다. <br>
(dynamic이란 새로운 measurement가 들어왔을 때 prediction이 가능하다는 말인듯) 
- 각 covariate(feature)가 각 event(risk)에 얼마나 영향을 미치는지 interpretation도 가능하다.
- longitudinal measurements의 temporal importance도 알 수 있다.<br>

# 1. Introduction & Motivation
## Survival analysis(생존분석)란 
- 어떤 사건의 발생 확률을 시간이란 변수와 함께 생각하는 통계 분석 및 예측 기법 <br> -> 데이터로부터 생존함수,위험함수를 추정하고 해석하는 것 <br> -> 관심있는 event의 발생시간과 covariate(feature)와의 관계를 알려줄 수 있음. 
- ex) 신규 가입 고객이 서비스를 언제(time)까지 이용할지(생존),언제 고객이 이탈할지(event = risk) ,어떤 활동(covariate = feature)이 고객 유지(생존)에 영향을 미치는지 분석,  
  - survival function(생존함수) : 시간 t 이후에 생존할 확률 
  - hazard function(위험함수) : 특정시간 t에 event가 발생할 확률 -> 예를 들어 event가 고객의 이탈일 때 위험함수 모양을 보고 고객에게 이벤트나 혜택을 제공할 타이밍을  결정할 수 있음.
  - Survival analysis(생존분석)with competing risks(event) : 
    - event가 여러개인데, 동시에 일어나지는 못함. 예를 들어 사망원인.-> categorical한 컬럼은 모두 이벤트가 될 수 있을 듯 
  - CIF(누적위험함수) : t 시점 전까지 고객이 이탈할 확률을 모두 더한 것.<br>
![image](https://user-images.githubusercontent.com/80091008/204154561-88393ba0-7082-49af-b1e7-c6604237fbdd.png)

## 기존 Survival analysis model의 문제점
- 매년 데이터가 측정 되더라도, 보통 last available measurement를 기반으로 분석됨. <br> 
-> it is essential to incorporate longitudinal measurements rather than discarding valuable information recorded over time, this allows us to make better risk assessments on the clinical events.
### (1)Joint model
- still maintain a propotional hazard assumption -> 시간과 관계없이 위험함수가 일정하다는 가정 
### (2)Landmarking
- not fully dynamic; survival predictions are only available at the predefined landmarking times, not at times at which new measurements are obtained. 
- it makes assumptions about the underlying stochastic process for the survival model, which may not be true in practice -> limiting the model in terms of learning the relationships between
the covariates and events of interest. 
- only incorporates a subset of the longitudinal history up to the landmarking time,
which may result in information loss when making predictions
### (3)기존deep network 
- provide only static survival analysis: use only current information to perform the survival predictions and most of theworks focus on a single risk rather than multiple risks. 
### Dynamic- Deephit 
DynamicDeepHit learns, on the basis of the available longitudinal measurements, a data-driven distribution of first hitting times.

# 2. Problem Formulation
## A. Time-to-Event Data
![image](https://user-images.githubusercontent.com/80091008/204130257-c5cf37d3-afd7-4331-981e-6bd34de62f8f.png)

![image](https://user-images.githubusercontent.com/80091008/204131044-38373aba-6ce0-4a2c-b60d-302a3d16070e.png)

- observed covariates
  - static (time-invariant) and time-varying covariates that are recorded for a period of time 
![image](https://user-images.githubusercontent.com/80091008/204193897-2432cd29-14c3-4818-8914-66bbfbdd66d2.png)

- 
![image](https://user-images.githubusercontent.com/80091008/204195537-1d12d5a3-324e-4d1d-8eb4-a096ba8e9de8.png)
- time-to-event(s) : 불연속적이고, irregularg하고 t_max 즉 limit이 있는 데이터
- a label indicating the type of event (e.g., death or adverse clinical event) including right-censoring. 
## B. Cumulative Incidence Function(CIF)
- probability that a particular event k∗ ∈ K occurs on or before time τ ∗ (conditioned
on the history of longitudinal measurements X ∗)
- longitudinal measurements have been recorded up to t∗_J
- x 특성을 가진 샘플이, t*시점 내에 이벤트 k*가 발생할 확률을 구하는 것
![image](https://user-images.githubusercontent.com/80091008/204131119-15f55806-20c6-4dfa-a119-4b09c110a83a.png)
![image](https://user-images.githubusercontent.com/80091008/204131136-573fc09d-85a5-4c7e-bb10-a06fbf5ee82b.png)
- CIF true값 몰라서 추정값 쓸거임. 

# 3.DynamicDeepHit 
- learns, on the basis of the available longitudinal measurements, a data-driven distribution of first hitting times of competing events.
- learns the complex relationships between trajectories and survival probabilities
* - Competing risks are not independent and must be treated jointly 

## Network Architecture
![image](https://user-images.githubusercontent.com/80091008/204131700-3719c7f2-582b-4d9b-a004-1d86421fb26f.png)

### 1. shared subnetwork
-  handles the history of longitudinal measurements and predicts the next measurements of time-varying covariates
-  encodes the information in longitudinal measurements into a fixed-length vector (context vector) using RNN
  - We employ a temporal attention mechanism [18] in the hidden states of the RNN structure when constructing the context vector 
    - access the necessary information, which has progressed along
with the trajectory of the past longitudinal measurements, by
paying attention to relevant hidden states across different time stamps
#### 1.1 RNN(GRU) 
- GRU 
  - ![image](https://user-images.githubusercontent.com/80091008/204149136-07ec2455-0274-4e06-8474-dc22564d169d.png) 
![image](https://user-images.githubusercontent.com/80091008/204149207-c05d6cd9-bebf-4827-a3c1-4563b4cfe6ab.png) ![image](https://user-images.githubusercontent.com/80091008/204149243-5f373525-e67e-44f2-8434-465ed40a118b.png)
- For each time stamp j = 1,...J − 1,
the RNN structure takes a tuple of $(x_j , m_j , δ_j )$ as an input and
outputs $(y_j , h_j )$ , where y_j is the estimate of time-varying covariates after time $δ_j$ has elapsed, i.e., $x_j+1$ and $h_j$ is the hiddenstate at time stamp j 


#### 1.2 Temporal Attention 
- to unravel temporal importance of the history of measurements in making risk predictions
![image](https://user-images.githubusercontent.com/80091008/204150014-ffb19bc3-c79f-46af-9d44-d0ddcc3c6673.png)
![image](https://user-images.githubusercontent.com/80091008/204150045-f198b821-149a-4331-8ec9-f38a2c30b101.png)

### 2. cause-specific subnetwork
-  Input : shared Sub-network를 통과하고 나온 context vector와 the last measurements
- 대상이 되는 Event의 개수만큼 Cause-Specific Sub-network를 구성(기존의 생존분석 방법들과는 달리 여러 이벤트에 대해서 분석할 수 있다는 점이 DeepHit의 강점이었음)
- 각 Event별 Cause-Specific Sub-network를 통과
- estimate the joint distribution of the first hitting time and competing events
that is further used for risk predictions.
 
![image](https://user-images.githubusercontent.com/80091008/204154686-703a8869-2562-45ac-b0fa-b3b04ceeb74d.png)
(= probability of the first hitting time of a specific cause  k)
### 3. Output layer

![image](https://user-images.githubusercontent.com/80091008/204200385-cad04b7b-0def-474d-8fba-08021a3cf925.png)

- Event 별 Output Layer 벡터들을 모두 이어붙이고, Softmax 함수를 통과
- 이걸로 CIF 추정값 구해

## Training Dynamic-Deephit
### 1.Log-Likelihood Loss 

![image](https://user-images.githubusercontent.com/80091008/204212030-1ce9341f-4a4b-4df9-b61d-4d1e379992d5.png)

- 이벤트 발생 시간에 대한 Loss 함수
- the negative log-likelihood of the joint distribution of the first hitting time and events, 
which is necessary to capture the first hitting time in the right-censored data
  - (not censored; i번째 샘플이 이벤트가 발생한 경우):  captures both the “event” & “time” at which the event occurs -> 이벤트가 발생하는 시간을 잘 맞출수록 Loss 함수가 감소
  - (censored ; i번째 샘플이 이벤트가 발생하지 않은 경우): captures “time” censored -> 이것은 Censoring 데이터(이벤트 발생 여부를 모르는 데이터)에 대하여, 관측 시점 이전까지 아무 이벤트도 발생하면 안되게 하는 Loss 함수

### 2.Ranking Loss 

![image](https://user-images.githubusercontent.com/80091008/204212086-3a71b065-e123-4a3b-ab91-7ec8011f44f1.png)

- 이벤트가 발생한 시점이 다른 두 샘플로부터 이벤트 발생 순서를 맞히는 Loss 함수
- i번 째 샘플이 j번 째 샘플보다 이벤트 k가 먼저 발생했을 때에 A는 1을 반환하고, 두 샘플의 CIF 추정치의 차이가 클수록 L2가 작아짐. 즉, 모든 샘플 쌍들의 순서를 맞히는데, CIF 추정치의 차이가 최대한 커지도록 Loss 함수가 설계
-  concentrate on discriminating estimated individual risks for each cause
- estimated CIFs calculated at different times
- to fine-tune network to each “cause-specific estimated CIF”
- penalizes incorrect ordering of pairs
- adapts the idea of concordance
( = patient who dies at s should have higher risk at time s , than a patient who survived longer than s )
  - coefficients αk : chosen to trade off ranking losses of the k-th competing event
    - assume here that the coefficients αk are all equal (i.e. αk=α )
  - η(x,y) : convex loss function
    - use the loss function  η(x,y)=exp(−(x−y)σ. ).

### 3.Prediction Loss

![image](https://user-images.githubusercontent.com/80091008/204212167-0ade8d6a-313f-401d-b256-7ca800f24226.png)

- incorporates the prediction error on trajectories of timevarying covariates to capture the hidden representations of the
longitudinal history and to regularize the network.
# 4. Experiment 
## data
- UK Cystic Fibrosis Registry 
- 5,883 patients 
- between 연간 2009-2015. 
 



 