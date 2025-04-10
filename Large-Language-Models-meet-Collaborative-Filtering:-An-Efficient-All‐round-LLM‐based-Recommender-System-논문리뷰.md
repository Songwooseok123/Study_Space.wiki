- 논문 제목: Large Language Models meet Collaborative Filtering: An Efficient All‐round LLM‐based Recommender System
- 학회 및 출판 정보: KDD 2024/08 (ACM SIGKDD Conference on Knowledge Discovery and Data Mining)
- 저자: Sein Kim, Hongseok Kang,...등 카이스트와 네이버
-----------------------------------------------------------------------------------
![image](https://github.com/user-attachments/assets/14a33e1a-94fa-4457-b1e5-458a3676809c)

# 요약
이 논문은 기존의 협업 필터링(Collaborative Filtering) 기반 추천 시스템이 콜드 스타트(cold start) 상황에서는 한계가 있다는 점을 지적하며, 이를 보완하기 위해 **LLM**을 활용한 "A-LLMRec"라는 새로운 추천 시스템을 제안함.

- 기존 CF 모델이 학습한 **사용자/아이템 임베딩 (협업 지식)** 을 그대로 활용하면서, LLM의 추론 능력과 표현력을 함께 사용하는 방식입니다.
- 콜드/웜 시나리오 모두에서 강력한 성능
  - 콜드: 데이터 부족 상황 (예: 신규 사용자/아이템)
  - 웜: 데이터가 풍부한 상황 (기존 사용자/아이템)
- 모델 독립적(model-agnostic)
  - 다양한 기존 CF 시스템과 결합 가능
- 일반적인 LLM 추천 시스템처럼 무거운 파인튜닝(fine-tuning)이 필요 없음
- 자연어 생성까지 가능(예를 들어, 사용자의 선호 장르 예측)

# 필요한 사전 지식
- [Collaborative Filtering (CF)]https://github.com/Songwooseok123/Study_Space/wiki/%EC%B6%94%EC%B2%9C%EC%8B%9C%EC%8A%A4%ED%85%9C-%EC%8A%A4%ED%84%B0%EB%94%94-(%EC%98%88%EC%A0%95)

# Introduction

# Method
MoA 기법의 핵심 아이디어는 대규모 언어 모델(LLM)이 다른 모델의 답변을 참고할 때 더 높은 품질의 응답을 생성할 수 있다는 점에서 시작하고 있습니다. 즉, 여러 LLM들의 답변을 서로의 답변을 참고할 수 있도록 하여 협력성(collaborativeness)을 갖추게 함으로써, 최종 답변의 성능을 높이는 것입니다. 이렇게 하면 중간 결과물의 품질이 낮더라도 최종 답변의 품질을 크게 높일 수 있습니다.

계층 구조: MoA 프레임워크는 여러 LLM 에이전트로 구성된 다층 구조를 사용합니다. 각 에이전트는 이전 계층의 응답을 개선하여 최종 출력을 점진적으로 향상시킵니다.

모델 다양성: 프레임워크는 각 계층에서 다양한 LLM을 사용하는 것을 강조합니다. 다양한 모델이 결합될 때 더 풍부하고 세밀한 응답을 생성할 수 있습니다.

반복적 개선: 반복적인 과정은 생성된 텍스트를 지속적으로 개선할 수 있게 하며, 여러 모델의 협력적 합성을 통해 최상의 결과를 도출합니다.


# Evaluation

# Related Work

# Conclusion

