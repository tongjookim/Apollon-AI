# **Apollon Project: 고전 문헌 및 한국어 딥러닝 챗봇 개발 가이드**
이 문서는 Open Greek and Latin (OGL) 프로젝트 데이터를 기반으로 한 고전어 및 한국어 챗봇 '아폴론(Apollon)'의 개발 현황과 기술 사양을 정리한 문서입니다.
## **1. 프로젝트 개요**
- **이름**: Apollon (델피의 신탁에서 영감을 얻음)
- **목적**: OGL 프로젝트의 그리스어/라틴어 원전을 학습하여 고전의 지혜를 전하고, 나아가 신경망 번역(NMT)을 통해 한국어와 고전어를 잇는 대화 시스템 구축.
- **데이터 라이선스**: CC BY-SA 4.0 (OGL 데이터 기준)
## **2. 기술 스택 및 환경 (WSL2/Ubuntu)**
- **언어**: Python 3.12+
- **딥러닝**: TensorFlow / Keras (LSTM, Bidirectional LSTM)
- **형태소 분석**: Konlpy (Okt) - 한국어 엔진용
- **핵심 라이브러리**:\
  pip install tensorflow numpy konlpy lxml
## **3. 핵심 모듈 요약**
### **3.1. 고전어 엔진 (OGL Parser & LSTM Learner)**
- **기능**: OGL의 EpiDoc XML 파일에서 본문(<p>, <l>) 추출 및 단어 단위 학습.
- **특징**: temperature 기반의 확률적 샘플링을 통해 문장의 창의성 조절.
- **주요 파일**: ogl\_chatbot\_system.py, ogl\_chatbot\_app.py
### **3.2. 한국어 엔진 (KoreanChatbotEngine)**
- **기능**: 한국어 교착어 특성을 반영한 형태소 단위 토큰화 학습.
- **특징**:
  - okt.morphs를 사용해 단어와 조사를 분리하여 문법적 패턴 학습 유도.
  - Bidirectional LSTM을 채택하여 문장의 전후 맥락 파악 능력 강화.
- **주요 파일**: korean\_chatbot\_engine.py
## **4. 해결된 주요 이슈 및 팁**
- **단어 무작위 나열 문제**:
  - **원인**: 단어 단위 토큰화의 한계 및 학습 부족.
  - **해결**: 형태소 분석기 도입, 양방향(Bidirectional) 레이어 추가, 에포크(Epochs) 상향(100회 이상).
- **Temperature 제어**: 0.7~0.8 수준에서 '신탁'다운 적절한 창의성 발현.
- **CUDA/GPU 경고**: WSL 환경에서 GPU 미인식 시 CPU로 정상 작동 확인 (초기 테스트 단계).
## **5. 향후 작업 로드맵 (Gemini CLI 연동 방향)**
1. **모델 저장 및 로드**: .h5 또는 SavedModel 형식으로 가중치 저장 기능 추가.
1. **NMT (번역) 레이어 통합**:
   1. Gemini API를 호출하여 [한국어 입력 -> 그리스어 변환 -> 아폴론 응답 -> 한국어 번역] 파이프라인 구축.
1. **데이터 확충**: OGL 전체 데이터셋 파싱 및 병렬 코퍼스(그리스어-영어) 구축.
1. **Fine-tuning**: Transformer 기반 모델로의 아키텍처 업그레이드 검토.

**Note**: 이 문서는 Apollon 프로젝트의 기초 설계도입니다. Gemini CLI를 통해 "이 문서의 내용을 바탕으로 한국어 엔진에 모델 저장 기능을 추가해줘"와 같이 요청하여 작업을 이어나가십시오.

