- **논문 제목:** Large Language Models meet Collaborative Filtering: An Efficient All‐round LLM‐based Recommender System
- **학회 및 출판 정보:** KDD 2024/08 (ACM SIGKDD Conference on Knowledge Discovery and Data Mining)
- **저자:** Sein Kim, Hongseok Kang,...(카이스트/네이버)
-----------------------------------------------------------------------------------

# 1. 연구 동기 및 요약 
![image](https://github.com/user-attachments/assets/a951caf1-c583-49c0-a68b-459273d89ca7)


**이 논문은 기존 추천 시스템의 한계(cold/warm 시나리오에 대한 성능 저하)를 보완하기 위해 LLM을 활용한 새로운 추천 시스템, **"A-LLMRec"** 을 제안함.**

![image](https://github.com/user-attachments/assets/a496e93b-44fe-42a5-a32a-4dca6b9bf666)


Figure 1: Comparisons between collaborative filtering model (SASRec), modality-aware model (i.e., MoRec), and LLMbased model (i.e., TALLRec) under the cold/warm1 scenarios on Amazon Movies/Video Games dataset (Hit@1)2.

- 협업 필터링(Collaborative Filtering RecSys) 기반 방법의 한계 
  - 콜드(cold) 시나리오 상황에서는 한계가 있다는 점
    - 참고로, cold 시나리오: 추천 시스템에서 데이터가 적은 경우(추천시스템의 초기상태로써 사용자 또는 아이템간의 관계나 상호작용 데이터가 적거나 없는 경우)
    - warm 시나리오:  cold와 반대로, 상호작용 데이터가 맣은 경우   
- CF(Collaborative Filtering)의 한계를 보완하기 위해 **modality-aware 추천 시스템, llm 기반 추천시스템**이 등장 
  - 기존 CF에 비해서 cold 시나리오에 대한 효과는 좋았지만, Collaborative knowledge(사용자-상품 상호작용 정보)의 부족으로 warm 시나리오에 대한 성능은 안 좋음 
    - 즉, textual information에만 의존함, 따라서 Warm 시나리오에선 기존 CF보다 성능이 안 좋음
    - 즉, Cold/Warm 상황에서 모두 Collaborative knowledge와 Text knowledge를 활용할 수 있도록, 기존 CF와 LLM을 결합하고 잠재공간을 Align하는 방법이 필요함. 
- **본 논문 제안 방법:**
  - 기존 CF 모델이 학습한 **사용자/아이템 임베딩** 을 그대로 활용하면서, LLM의 추론 능력과 표현력을 함께 사용하는 방식
  - 구체적으로, CF의 아이템 임베딩을 LLM의 토큰 공간과 정렬(alignment)시키는 **정렬 네트워크(alignment network)를 고안**

- 특징
  - 콜드/웜 시나리오 모두에서 강력한 성능
  - 모델 독립적(model-agnostic): 기존 CF 모델이나 LLM과 쉽게 결합할 수 있다. 
  - CF-RecSys, LLM 둘 다 학습 필요없음, 둘 사이를 연결하는 정렬 네트워크(alignment network)만 학습시키면 됨.
  - 자연어 생성까지 가능(예를 들어, 사용자의 선호 장르 예측)

# 2. Related Works 
[추천 시스템 정리](https://github.com/Songwooseok123/Study_Space/wiki/%EC%B6%94%EC%B2%9C%EC%8B%9C%EC%8A%A4%ED%85%9C-%EC%8A%A4%ED%84%B0%EB%94%94-(%EC%98%88%EC%A0%95))
- Collaborative Filtering (CF)
  - Cold 시나리오에 대한 한계 존재
- Modality-aware Recommender System
  - CF의 Cold 시나리오에 대한 한계를 해결하기 위한 방법으로 사용자나 아이템의 모달리티 정보(예: 사용자 인구통계, 아이템 제목, 설명 또는 이미지 등)를 활용
- LLM-based Recommender Systeams
  - TALLRec: converts the conventional recommendation task into an instruction text and uses it  for fine-tuning, it still fails to explicitly capture the collaborative  knowledge that is crucial in warm scenarios.


# 3. 문제 정의 
## Notations
- **(𝑈, 𝐼, 𝒯, S) ∈ 𝒟**  
  → historical user-item interaction dataset (사용자와 아이템의 과거 상호작용 데이터를 의미)

  - **𝑈**: 사용자 집합  
    - U = {u1, u2, ..., uN}
  - **𝐼**: 아이템 집합  
    - 영화 추천이라면 영화들의 집합.
    - **i ∈ 𝐼 → (tⁱ, dⁱ) ∈ 𝒯**  
      → 아이템 i는 제목(tⁱ)과 설명(dⁱ)의 정보를 가진다.

  - **𝒯**: 아이템 제목(title) + 설명(description) 집합  
  - **S**: 아이템 시퀀스(sequence) 집합  
    - Sᵘ: 한 사용자 u가 순서대로 클릭한 아이템들.
    - **Sᵘ = (i₁ᵘ, i₂ᵘ, ..., iₖᵘ, ..., iₛᵘᵘ) ∈ S**  
      → 사용자의 아이템 상호작용 시퀀스 (user u의 interaction 순서를 나타냄)


## Task
**Sequential Recommendation**: 사용자의 아이템 상호작용 시퀀스를 기반으로 다음 아이템을 예측하는 것이 목표

- **E ∈ ℝ<sup>|𝐼|×d</sup>**  
  → 아이템 임베딩 행렬 (Collaborative Filtering 기반 추천 시스템을 위한)
  - |I|는 전체 아이템 개수, d는 임베딩 차원 수.

- **S = {SS¹, S², ..., S<sup>|𝑈|</sup>}**  
  → 모든 사용자의 interaction 시퀀스 집합

- **S<sub>1:k</sub><sup>u</sup> = (i₁ᵘ, ..., iₖᵘ) ⊂ Sᵘ**  
  → user u의 interaction 시퀀스에서 앞부분 k개만 사용한 것

- **E<sub>1:k</sub><sup>u</sup> = (E<sub>i₁ᵘ</sub>, ..., E<sub>iₖᵘ</sub>) ∈ ℝ<sup>k×d</sup>**  
  → 위 시퀀스에 해당하는 아이템 임베딩 벡터들의 시퀀스
  - 각각의 아이템 i에 대해 임베딩 벡터 Eᵢ를 가져온 것.
  - 이걸 CF의 입력으로 사용해서 다음 아이템을 예측

![image](https://github.com/user-attachments/assets/6cc13a18-966f-4534-b718-5c3501503b23)

- 모든 사용자 u에 대해서 그 사용자의 시퀀스를 앞에서부터 한 칸씩 늘려가면서 , 다음 아이템 i_{k+1}이 나올 확률을 예측하고, 그 확률들을 곱해서 전체 확률을 최대화하는 것. 즉, 과거에 본 아이템들(S₁:k)을 보고, 다음 아이템(iₖ₊₁)을 예측하는 모델을 학습한다.(위의 식의 값이 최대화가 되도록 Θ를 최적화 한다)
- 모든 사용자 u에 대해, 주어진 k개까지의 시퀀스 \( S_{1:k}^u \)로부터 다음 아이템 \( i_{k+1}^u \)을 예측하는 확률을 최대화하는 것이 목표.
- 모델 파라미터는 \( \theta \)로 표시됨.
- 이는 sequence-aware 추천 시스템에서 흔히 사용되는 방식으로, 예측 정확도를 높이기 위해 과거 시퀀스를 고려함.



# 4. Method


## Stage 1 : Alignment between Collaborative and Textual Knowledge

<img src="https://github.com/user-attachments/assets/20172db5-6402-4555-ac39-e97ac3a7d568" width="700"/>

![image](https://github.com/user-attachments/assets/2093cfb3-b95b-40f1-893d-efeeb422a271)

- 목적함수는 위와 같음. 

### 4.1.1 Loss_matching 
- CF에서 나온 Item embeddings(Collaborative knowledge)과 그와 관련된 Textual knowledge를 align하는 단계
- collaborative 정보가 담긴 아이템의 임베딩에 textual 정보를 주입하기 
- CF-RecSys(❄️)
- SBERT(🔥)
  - 아이템의 textual 정보(title+description)를 인코딩
- Alignment Network(🔥)  
  - 협업 필터링에서 얻은 아이템 시퀀스 정보와 SBERT에서 얻은 아이템 텍스트 정보를 동일한 공간에서 연결
  - 학습 방법
    - 아이템 시퀀스 정보와 텍스트 정보가 유사해지도록
    - 유저 Representation으로 아이템 추천을 잘 하도록 
### 4.1.2 Loss_item_recon, Loss_text_recon

### 4.1.3 Loss_Recommendataion



- 학습 후 Joint Collaborative-Text Embedding를 얻어내는 f_I encoder를 stage 2 에서 활용 
## Stage 2 : Alignment between Joint Collaborative-Text Embedding and LLM

<img src="https://github.com/user-attachments/assets/f6e087ff-e47f-4807-847f-50e1673473f1" width="700"/>

- LLM(❄️)

# 5. 실험 & 평가
다양한 상황에서 실험을 엄청 많이함. 
## 5.1 Datasets
- Amazon dataset에서 4개 카테고리
  - 영화, 게임, 뷰티, 장난감
## 5.2 Baselines

### Collaborative filtering (CF-RecSys)
- 다른 부가 정보 없이 collaborative information만 활용
- NCF, NextItNet, GRU4Rec, SASRec

### Modality-aware
- 아이템의 text 정보를 이용하지만 LLM을 기반으로하지 않는 방법론
- **MoRec, CTRL**: 두 단계로 구성된 방법론
  1. Text 정보를 기반으로 아이템 임베딩 획득
  2. 획득한 아이템 임베딩으로 CF-RecSys 모델 훈련 (본 실험 시 SASRec 활용)
- **Reformer**: collaborative 정보 없이 오직 text 정보만을 이용해 Longformer를 추천 과업 전용 언어 모델로 활용

### LLM-based
- **LLM-only**: facebook/opt-6.7b를 이용하여 해당 prompt로 추천과업 진행
- **TALLRec**: text 정보로만 구성된 prompt를 통해 LLM을 LoRA 방식으로 finetuning 진행
- **MLP-LLM**: A-LLMRec 구조에서 stage-1에서 획득한 사용자 및 아이템 임베딩 활용이 아닌,  
  frozen CF-RecSys에서 획득한 사용자 및 아이템 임베딩을 LLM의 임베딩 사이즈에 맞게 조정하여 활용한 경우
![image](https://github.com/user-attachments/assets/6573ac2e-f61c-4e6f-a742-352565537c59)

## 5.3 Experiments  
### Experimental Setup

- **Test item**: `i_{|S^u|}^u`  
- **Valid item**: `i_{1:|S^u|-1}^u`

- **Max length**: 별도 설정 없음

- **Candidate**: 총 20개의 아이템으로 구성  
  - target item을 제외하고 `I^u`에 포함되지 않은 아이템 중 19개 임의 선택

### 평가 지표: Hit Ratio@1

- **Hit@k**: k개의 아이템을 추천했을 때 추천된 아이템 안에 target item이 하나라도 포함된 경우  
  - 즉, target item의 수가 하나인 경우: `Hit@k = Recall@k`
### Implematation Details
- Backbone: facebook/opt-6.7b
- CF-RecSys: SASRec
- movies and tv 학습시 A6000 48GB 4장 사용 

## 5.4 Performance

- **A-LLMRec > collaborative 정보를 반영하지 않는 LLM 기반 방법론들** (LLM-only, TALLRec)  
  ▪ Collaborative 정보를 반영하는 것이 추천 과업 성능 향상에 도움 됨

- **A-LLMRec > MLP-LLM**  
  ▪ CF-RecSys로부터 얻은 임베딩을 LLM에 거의 직접 활용(차원 변환)하는 방식은 그렇게 효과적이지 않음  
  ▪ A-LLMRec의 alignment 과정의 효과로 보임

- **LLM-only**가 LLM 기반 방법들 중 가장 성능 안 좋음  
  ▪ LLM으로 하여금 단순히 prompt 통해 추천 과업을 진행하는 것에는 한계 존재

- **SASRec > TALLRec**  
  ▪ LLM을 fine-tuning하여도 text 정보만 있으면 안 됨

- **SASRec > Modality-aware**  
  ▪ text 정보가 더 강조되어 collaborative 정보를 학습하는 데 오히려 방해함

### Cold/Warm Item Scenarios

- **Interaction 수 기준 상위 35% → warm item / 하위 35% → cold item**
  ▪ 학습 시, 기존과 동일하게 모든 데이터 활용  
  ▪ 평가 시, target item의 cold/warm item 구분 후 각각 평가

- **Cold scenario**: TALLRec > SASRec  
- **Warm scenario**: SASRec > TALLRec  
  ▪ 선행 연구들의 결과와 유사함

- **Cold scenario**: A-LLMRec(SBERT) > A-LLMRec  
- **Warm scenario**: A-LLMRec > A-LLMRec(SBERT)  
  ▪ Cold에서는 조금이라도 textual 정보를 더 활용하는 것이 유리  
  ▪ Warm에서는 collaborative 정보 활용이 더 유리  
  ▪ **결론**: Cold/warm 및 모든 데이터셋에서 **A-LLMRec > other baselines**

- Cold/warm item

### Cold user -> 여기부터는 영상 보면서 정리... 
### Cross-domain 
### Few-shot  


# Conclusion

