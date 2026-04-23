import os
import datetime
from ogl_chatbot_system import OGLLearningModule, OGLParser, OGLDataGenerator

# --- 사용자 정의 템플릿 엔진 ---

class ApollonTemplate:
    """
    파이썬 기본 기능만으로 구현한 간단한 프롬프트 템플릿 클래스.
    """
    def __init__(self, template_string):
        self.template = template_string

    def format(self, **kwargs):
        return self.template.format(**kwargs)

# --- 자체 규칙 기반 신탁 생성기 ---

class ApollonInternalOracle:
    """
    외부 API 없이, 키워드와 규칙에 기반하여 신탁을 생성하는 클래스.
    """
    def __init__(self):
        self.rules = {
            "deum": "신(deum)의 뜻이",
            "verbum": "말씀(verbum)을 통해",
            "lux": "빛(lux)으로",
            "sapientia": "지혜(sapientia)가",
            "ego": "스스로(ego)를 아는 것이",
            "tu": "그대(tu)의 길을",
            "nos": "우리(nos)의 운명을",
            "ratio": "이성(ratio)으로",
        }
        self.endings = [
            "밝히리라.",
            "이끌 것이다.",
            "드러나리라.",
            "시험에 들게 하리라."
        ]
        self.default_response = "흩어진 단어들 속에서 미래의 실마리를 찾으라."

    def __call__(self, keywords):
        if not keywords:
            return self.default_response

        response_parts = [self.rules[kw] for kw in keywords if kw in self.rules]
        
        if not response_parts:
            return self.default_response

        ending_index = len(response_parts) % len(self.endings)
        chosen_ending = self.endings[ending_index]
        
        prophecy = " ".join(response_parts) + " " + chosen_ending
        return prophecy

# --- 지능형 엔진 ---

class ApollonIntelligentEngine:
    """
    자체 제작한 템플릿과 규칙 기반 신탁 생성기를 사용하는 엔진.
    """
    def __init__(self, model_path="ogl_model_v1"):
        print(f"[System] 지능형 엔진 초기화... '{model_path}'에서 모델을 로드합니다.")
        self.lstm_module = OGLLearningModule()
        try:
            self.lstm_module.load_model(model_path)
        except Exception as e:
            print(f"[Warning] 모델 로드 실패: {e}. LSTM 키워드 생성기가 시뮬레이션 모드로 작동합니다.")
            pass

        self.oracle = ApollonInternalOracle()
        self.log_file = "conversation_log.txt"

    def start_training(self, epochs=50, data_path="../data/OGL_Greek_Texts/First1KGreek", model_path="ogl_model_v1", batch_size=128, limit_data=None, embedding_dim=100, lstm_units=150):
        """
        메모리 효율적인 데이터 제너레이터를 사용하여 전체 학습 파이프라인을 실행합니다.
        """
        print(f"[System] 데이터 로딩 시작: {data_path}")
        parser = OGLParser(data_path)
        corpus = parser.load_all_data(limit=limit_data)

        if not corpus:
            print("[Error] 학습할 데이터를 찾을 수 없습니다. 데이터 경로를 확인해주세요.")
            return

        print(f"[System] {len(corpus)}개의 문서 로드 완료.")
        if len(corpus) > 100000:
            print("[Warning] 로드된 문서의 수가 많아 메모리 부족(OOM) 오류가 발생할 수 있습니다.")
            print("          '--limit_data' 인자를 사용하여 학습 데이터 양을 줄이는 것을 권장합니다. (예: --limit_data 10)")
        
        training_module = OGLLearningModule()
        
        try:
            training_module.prepare_tokenizer(corpus)
        except ValueError as e:
            print(f"[Error] 토크나이저 준비 실패: {e}")
            return

        print("[System] 모델 빌드 중...")
        training_module.build_model(embedding_dim=embedding_dim, lstm_units=lstm_units)
        
        print("[System] 데이터 제너레이터 생성 중...")
        data_generator = OGLDataGenerator(
            corpus,
            training_module.tokenizer,
            training_module.max_len,
            training_module.total_words,
            batch_size=batch_size
        )
        
        print(f"[System] 모델 학습 시작... (에포크: {epochs})")
        training_module.train(data_generator, epochs=epochs)
        
        print(f"[System] 모델 저장 중: {model_path}")
        training_module.save_model(model_path)
        
        print("[System] 모든 학습 작업 완료.")
        self.lstm_module = training_module
        print("[System] 엔진이 새로 학습된 모델을 장착했습니다.")

    def get_prophecy(self, user_input, seed_text="verbum"):
        raw_words_sequence = self.lstm_module.generate_response(seed_text, next_words=5, temperature=0.8)
        unique_words = list(dict.fromkeys(raw_words_sequence.split()))
        final_prophecy = self.oracle(unique_words)
        self._log_conversation(user_input, final_prophecy)
        
        return {
            "raw_words": raw_words_sequence,
            "keywords": ", ".join(unique_words),
            "prophecy": final_prophecy
        }

    def _log_conversation(self, user_input, prophecy):
        with open(self.log_file, "a", encoding="utf-8") as f:
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(f"[{timestamp}]\n")
            f.write(f"User: {user_input}\n")
            f.write(f"Apollon: {prophecy}\n")
            f.write("----------------\n")
