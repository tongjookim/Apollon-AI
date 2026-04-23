import os
import pickle
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional, Input
from konlpy.tag import Okt

# 로그 메시지 억제 (GPU 관련 경고 무시)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

class KoreanChatbotEngine:
    """
    한국어의 형태소적 특성을 반영하여 문맥을 파악하고 문장을 생성하는 엔진
    """
    def __init__(self):
        self.okt = Okt()
        self.tokenizer = Tokenizer(oov_token="<OOV>")
        self.max_len = 0
        self.model = None
        self.total_words = 0

    def tokenize_korean(self, text):
        """
        한국어 문장을 형태소 단위로 분리하여 학습 효율을 높임
        """
        tokens = self.okt.morphs(text)
        return " ".join(tokens)

    def prepare_data(self, raw_corpus):
        """
        형태소 분석 후 학습용 시퀀스(N-gram) 생성
        """
        if not raw_corpus:
            raise ValueError("학습 데이터가 부족합니다.")

        print("[System] 한국어 형태소 분석 및 전처리 중...")
        processed_corpus = [self.tokenize_korean(sentence) for sentence in raw_corpus]
        
        self.tokenizer.fit_on_texts(processed_corpus)
        self.total_words = len(self.tokenizer.word_index) + 1
        
        sequences = []
        for line in processed_corpus:
            token_list = self.tokenizer.texts_to_sequences([line])[0]
            for i in range(1, len(token_list)):
                n_gram = token_list[:i+1]
                sequences.append(n_gram)
        
        if not sequences:
            return None, None

        self.max_len = max([len(x) for x in sequences])
        sequences = np.array(pad_sequences(sequences, maxlen=self.max_len, padding='pre'))
        
        X, y = sequences[:, :-1], sequences[:, -1]
        y = tf.keras.utils.to_categorical(y, num_classes=self.total_words)
        
        return X, y

    def build_model(self, embedding_dim=128):
        """
        양방향 LSTM을 사용하여 문장 구조 학습 능력을 강화
        """
        self.model = Sequential([
            Input(shape=(self.max_len - 1,)),
            Embedding(input_dim=self.total_words, output_dim=embedding_dim),
            Bidirectional(LSTM(150, return_sequences=True)),
            Dropout(0.2),
            LSTM(100),
            Dense(self.total_words, activation='softmax')
        ])
        
        self.model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
        print("[System] 한국어 특화 모델 빌드 완료.")
        return self.model
\
    def train(self, X, y, epochs=50, model_dir="korean_model_v1"):
        print(f"[System] 학습 시작 (에포크: {epochs})...")
        self.model.fit(X, y, epochs=epochs, verbose=1)
        self.save_model(model_dir)

    def save_model(self, folder_path="korean_model"):
        """
        모델을 .keras 형식으로 저장하고 토크나이저 및 설정을 백업
        """
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        
        # 1. Keras 모델 저장 (.keras 형식)
        model_path = os.path.join(folder_path, "saved_model.keras")
        self.model.save(model_path)
        
        # 2. 토크나이저 저장
        tokenizer_path = os.path.join(folder_path, "tokenizer.pickle")
        with open(tokenizer_path, 'wb') as handle:
            pickle.dump(self.tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
            
        # 3. 기타 설정 저장
        config_path = os.path.join(folder_path, "config.json")
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump({'max_len': self.max_len, 'total_words': self.total_words}, f)
            
        print(f"[System] 한국어 모델 및 설정이 '{folder_path}'에 저장되었습니다.")

    def load_model(self, folder_path="korean_model"):
        """
        저장된 모델 및 설정을 로드
        """
        # 1. Keras 모델 로드 (.keras 형식)
        model_path = os.path.join(folder_path, "saved_model.keras")
        self.model = tf.keras.models.load_model(model_path)
        
        # 2. 토크나이저 로드
        tokenizer_path = os.path.join(folder_path, "tokenizer.pickle")
        with open(tokenizer_path, 'rb') as handle:
            self.tokenizer = pickle.load(handle)
            
        # 3. 기타 설정 로드
        config_path = os.path.join(folder_path, "config.json")
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
            self.max_len = config['max_len']
            self.total_words = config['total_words']
        print(f"[System] 한국어 모델 및 설정이 '{folder_path}'에서 로드되었습니다.")

    def generate_sentence(self, seed_text, next_words=10, temperature=0.7):
        """
        Temperature 샘플링을 적용한 한국어 문장 생성
        """
        if self.model is None:
            return "[Error] 모델이 학습되지 않았습니다. 먼저 모델을 학습하거나 로드해주세요."
        
        if self.total_words == 0:
            return "[Error] 모델의 단어 사전이 비어있습니다. 학습이 올바르게 완료되었는지 확인해주세요."

        for _ in range(next_words):
            # 현재 입력문을 형태소 단위로 토큰화
            tokenized_input = self.tokenize_korean(seed_text)
            token_list = self.tokenizer.texts_to_sequences([tokenized_input])[0]
            token_list = pad_sequences([token_list], maxlen=max(1, self.max_len - 1), padding='pre')
            
            preds = self.model.predict(token_list, verbose=0)[0]
            
            # 확률 분포 조정
            preds = np.log(preds + 1e-7) / temperature
            exp_preds = np.exp(preds)
            preds = exp_preds / np.sum(exp_preds)
            
            predicted_idx = np.random.choice(range(self.total_words), p=preds)
            
            output_word = ""
            for word, index in self.tokenizer.word_index.items():
                if index == predicted_idx:
                    output_word = word
                    break
            
            if not output_word: break
            seed_text += " " + output_word
        
        # 형태소 단위로 생성된 텍스트의 공백을 제거하여 자연스러운 한국어로 변환
        return seed_text.replace(" ", "")

if __name__ == "__main__":
    # 간단한 테스트용 코퍼스
    korean_corpus = [
        "안녕하세요 아폴론입니다.",
        "델피의 신탁을 들어보시겠습니까?",
        "지혜는 스스로를 아는 것에서 시작됩니다.",
        "오늘 날씨가 정말 화창하고 좋네요.",
        "인생은 짧고 예술은 깁니다."
    ]

    engine = KoreanChatbotEngine()
    X, y = engine.prepare_data(korean_corpus)
    if X is not None:
        engine.build_model()
        engine.train(X, y, epochs=20, model_dir="korean_model_v1")

        print("\n" + "-"*30)
        print("테스트 결과:", engine.generate_sentence("인생은", next_words=5))

        print("\n" + "-"*30)
        print("저장된 모델 로드 및 테스트")
        loaded_engine = KoreanChatbotEngine()
        loaded_engine.load_model("korean_model_v1")
        print("로드된 모델 테스트 결과:", loaded_engine.generate_sentence("인생은", next_words=5))
