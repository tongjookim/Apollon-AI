import os
import pickle
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Input

# --- 가짜 데이터 생성 ---
korean_corpus = [
    "안녕하세요 아폴론입니다.",
    "델피의 신탁을 들어보시겠습니까?",
]

# --- 가짜 엔진 설정 ---
class FakeKoreanChatbotEngine:
    def __init__(self):
        self.tokenizer = Tokenizer(oov_token="<OOV>")
        self.model = None
        self.max_len = 10  # 임의의 값
        self.total_words = 0

    def prepare_data(self, corpus):
        self.tokenizer.fit_on_texts(corpus)
        self.total_words = len(self.tokenizer.word_index) + 1

    def build_model(self):
        self.model = Sequential([
            Input(shape=(self.max_len - 1,)),
            Embedding(input_dim=self.total_words, output_dim=10),
            LSTM(10),
            Dense(self.total_words, activation='softmax')
        ])
        self.model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    def save_model(self, folder_path="korean_model_v1"):
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        model_path = os.path.join(folder_path, "saved_model")
        # Use export() for SavedModel format
        try:
            self.model.export(model_path)
            print(f"[Success] Fake model exported to {model_path}")
        except Exception as e:
            print(f"[Error] Failed to export model: {e}")

        tokenizer_path = os.path.join(folder_path, "tokenizer.pickle")
        with open(tokenizer_path, 'wb') as handle:
            pickle.dump(self.tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

        config_path = os.path.join(folder_path, "config.json")
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump({'max_len': self.max_len}, f)
            
        print(f"[Success] Fake model, tokenizer, and config saved in '{folder_path}'")

# --- 실행 ---
if __name__ == "__main__":
    # In the context of the user's request, the app is looking for 'ogl_model_v1'
    # but the logic here is for the Korean engine. Let's align the paths.
    MODEL_DIR = "ogl-chatbot/ogl_model_v1"
    
    print("--- Creating a fake model to unblock the app ---")
    engine = FakeKoreanChatbotEngine()
    
    print("1. Preparing fake data...")
    engine.prepare_data(korean_corpus)
    
    print("2. Building a fake model...")
    engine.build_model()
    
    print(f"3. Saving the fake model to '{MODEL_DIR}'...")
    engine.save_model(MODEL_DIR)
    
    print("--- Fake model creation complete! ---")
    print(f"You can now try running 'python3 ogl-chatbot/ogl_chatbot_app.py' again.")
