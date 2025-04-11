- **논문 제목:** Large Language Models meet Collaborative Filtering: An Efficient All‐round LLM‐based Recommender System
- **학회 및 출판 정보:** KDD 2024/08 (ACM SIGKDD Conference on Knowledge Discovery and Data Mining)
- **저자:** Sein Kim, Hongseok Kang,...(카이스트/네이버)
-----------------------------------------------------------------------------------
![image](https://github.com/user-attachments/assets/14a33e1a-94fa-4457-b1e5-458a3676809c)

# 요약
이 논문은 기존의 협업 필터링(Collaborative Filtering) 기반 추천 시스템이 콜드 스타트(cold start) 상황에서는 한계가 있다는 점을 지적하며, 이를 보완하기 위해 LLM을 활용한 새로운 추천 시스템, **"A-LLMRec"** 을 제안함.

- 기존 CF 모델이 학습한 **사용자/아이템 임베딩 (협업 지식)** 을 그대로 활용하면서, LLM의 추론 능력과 표현력을 함께 사용하는 방식입니다.
- 콜드/웜 시나리오 모두에서 강력한 성능
  - 콜드: 데이터 부족 상황 (예: 신규 사용자/아이템)
  - 웜: 데이터가 풍부한 상황 (기존 사용자/아이템)
- 모델 독립적(model-agnostic)
  - 다양한 기존 CF 시스템과 결합 가능
- 일반적인 LLM 추천 시스템처럼 무거운 파인튜닝(fine-tuning)이 필요 없음
- 자연어 생성까지 가능(예를 들어, 사용자의 선호 장르 예측)

# Introduction

# Related Works
- [Collaborative Filtering (CF)](https://github.com/Songwooseok123/Study_Space/wiki/%EC%B6%94%EC%B2%9C%EC%8B%9C%EC%8A%A4%ED%85%9C-%EC%8A%A4%ED%84%B0%EB%94%94-(%EC%98%88%EC%A0%95))
  - Cold 시나리오에 대한 한계 존재
  - 이를 해결하기 위해서, Modality-aware Recommender System
- Modality-aware Recommender System
- LLM-based Recommender Systeams


# Method

# Evaluation

# Related Work

# Conclusion

