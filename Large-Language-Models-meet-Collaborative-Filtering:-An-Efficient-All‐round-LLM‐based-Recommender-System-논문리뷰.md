- **논문 제목:** Large Language Models meet Collaborative Filtering: An Efficient All‐round LLM‐based Recommender System
- **학회 및 출판 정보:** KDD 2024/08 (ACM SIGKDD Conference on Knowledge Discovery and Data Mining)
- **저자:** Sein Kim, Hongseok Kang,...(카이스트/네이버)
-----------------------------------------------------------------------------------
![image](https://github.com/user-attachments/assets/14a33e1a-94fa-4457-b1e5-458a3676809c)

# 요약
이 논문은 기존의 협업 필터링(Collaborative Filtering) 기반 추천 시스템이 콜드 스타트(cold start) 상황에서는 한계가 있다는 점을 지적하며, 이를 보완하기 위해 LLM을 활용한 새로운 추천 시스템, **"A-LLMRec"** 을 제안함.

- 기존 LLM을 활용한 추천 기술
  - "사용자가 소비한 상품 이름들"을 단순히 텍스트 형태로 나열해 llm의 입력으로 넣어서 결과를 얻었다. ->Cold 시나리오에 대한 성능 저조
- 제안 방법:
  - 미리 학습된 협업 필터링 기반 추천 모델(CF-RecSys)로부터 사용자 선호도에 대한 정보(사용자-상품 상호작용 정보)를 추출
    - 순서가 있는 경우엔 SASRec, 없는 경우엔 NCF 사용

  - 추출한 정보를 A-LLMRec에 입력-> A-LLRec의 결과(협업 필터링 정보)와 "사용자가 소비한 상품 이름들"을 LLM에 입력  
  - 기존 CF 모델이 학습한 **사용자/아이템 임베딩 (협업 지식)** 을 그대로 활용하면서, LLM의 추론 능력과 표현력을 함께 사용하는 방식

- 특징
  - 콜드/웜 시나리오 모두에서 강력한 성능
    - 콜드: 데이터 부족 상황 (예: 신규 사용자/아이템)
    - 웜: 데이터가 풍부한 상황 (기존 사용자/아이템)
  - 모델 독립적(model-agnostic): 기존 CF 모델이나 LLM과 쉽게 결합할 수 있다. 
  - 일반적인 LLM 추천 시스템처럼 파인튜님 필요없음
  - 자연어 생성까지 가능(예를 들어, 사용자의 선호 장르 예측)

# Related Works
[추천 시스템 정리](https://github.com/Songwooseok123/Study_Space/wiki/%EC%B6%94%EC%B2%9C%EC%8B%9C%EC%8A%A4%ED%85%9C-%EC%8A%A4%ED%84%B0%EB%94%94-(%EC%98%88%EC%A0%95))
- Collaborative Filtering (CF)
  - Cold 시나리오에 대한 한계 존재
- Modality-aware Recommender System
  - CF의 Cold 시나리오에 대한 한계를 해결하기 위한 방법
- LLM-based Recommender Systeams


# 문제 정의 
이 문제는 **Sequence-Aware Recommender System**을 위한 모델로, 사용자의 아이템 상호작용 시퀀스를 기반으로 다음 아이템을 예측하는 것이 목표야. 아이템은 텍스트 정보(제목과 설명)도 포함되어 있어서, 콘텐츠 기반 정보도 함께 고려할 수 있을 가능성이 있어.

## Notations

- **𝑈**: 사용자 집합  
  - U = {u1, u2, ..., uN}
- **𝐼**: 아이템 집합  
  - 영화 추천이라면 영화들의 집합.
- **𝒯**: 아이템 제목(title) + 설명(description) 집합  
- **𝒮**: 아이템 시퀀스(sequence) 집합  
  - Sᵘ: 한 사용자 u가 순서대로 클릭한 아이템들.

- **(𝑈, 𝐼, 𝒯, 𝑆) ∈ 𝒟**  
  → historical user-item interaction dataset (사용자와 아이템의 과거 상호작용 데이터를 의미)

- **Sᵘ = (i₁ᵘ, i₂ᵘ, ..., iₖᵘ, ..., iₛᵘᵘ) ∈ 𝒮**  
  → 사용자의 아이템 상호작용 시퀀스 (user u의 interaction 순서를 나타냄)

- **i ∈ 𝐼 → (tⁱ, dⁱ) ∈ 𝒯**  
  → 아이템 i는 제목(tⁱ)과 설명(dⁱ)의 정보를 가진다.

---

## Task

- **E ∈ ℝ<sup>|𝐼|×d</sup>**  
  → 아이템 임베딩 행렬 (Collaborative Filtering 기반 추천 시스템을 위한)
  - |I|는 전체 아이템 개수, d는 임베딩 차원 수.

- **𝒮 = {S¹, S², ..., S<sup>|𝑈|</sup>}**  
  → 모든 사용자의 interaction 시퀀스 집합

- **S<sub>1:k</sub><sup>u</sup> = (i₁ᵘ, ..., iₖᵘ) ⊂ Sᵘ**  
  → user u의 interaction 시퀀스에서 앞부분 k개만 사용한 것

- **E<sub>1:k</sub><sup>u</sup> = (E<sub>i₁ᵘ</sub>, ..., E<sub>iₖᵘ</sub>) ∈ ℝ<sup>k×d</sup>**  
  → 위 시퀀스에 해당하는 아이템 임베딩 벡터들의 시퀀스
  - 각각의 아이템 i에 대해 임베딩 벡터 Eᵢ를 가져온 것.
  - 이걸 입력으로 사용해서 다음 아이템을 예측할 수 있어.

## Objective (목적 함수)

![image](https://github.com/user-attachments/assets/6cc13a18-966f-4534-b718-5c3501503b23)

- 모든 사용자 u에 대해서 그 사용자의 시퀀스를 앞에서부터 한 칸씩 늘려가면서 , 다음 아이템 i_{k+1}이 나올 확률을 예측하고, 그 확률들을 곱해서 전체 확률을 최대화하는 것. 즉, 과거에 본 아이템들(S₁:k)을 보고, 다음 아이템(iₖ₊₁)을 예측하는 모델을 학습한다.
- 모든 사용자 u에 대해, 주어진 k개까지의 시퀀스 \( S_{1:k}^u \)로부터 다음 아이템 \( i_{k+1}^u \)을 예측하는 확률을 최대화하는 것이 목표.
- 모델 파라미터는 \( \theta \)로 표시됨.
- 이는 sequence-aware 추천 시스템에서 흔히 사용되는 방식으로, 예측 정확도를 높이기 위해 과거 시퀀스를 고려함.

# Method
## Stage 1 
<img src="https://github.com/user-attachments/assets/2ad177af-a8ec-4fd4-baf7-62967afb0163" width="400"/>

- CF-RecSys(❄️)
- SBERT(🔥)
- Alignment Network(🔥)  
  - 협업 필터링에서 얻은 아이템 시퀀스 정보와 SBERT에서 얻은 아이템 텍스트 정보를 동일한 공간에서 연결
  - 학습 방법
    - 아이템 시퀀스 정보와 텍스트 정보가 유사해지도록
    - 유저 Representation으로 아이템 추천을 잘 하도록 
## Stage 2 
<img src="https://github.com/user-attachments/assets/f6e087ff-e47f-4807-847f-50e1673473f1" width="400"/>

- LLM(❄️)

# Evaluation: 다양한 상황에서 우수한 성능
- Cold/warm item
- Cold user 
- Cross-domain 
- Few-shot  

# Related Work

# Conclusion

