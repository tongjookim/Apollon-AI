import os
import glob
import pickle
import json
import math
import numpy as np
import xml.etree.ElementTree as ET
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Input
from tensorflow.keras.utils import to_categorical

# 로그 메시지 억제 (GPU 관련 경고 등 제외)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

DEFAULT_FILTERS = '!"#$%&()*+,-./:;<=>?@[\]^_`{|}~\t\n'

class OGLParser:
    """
    Open Greek and Latin 프로젝트의 TEI/XML 파일을 파싱하여 텍스트를 추출하는 클래스
    """
    def __init__(self, directory_path):
        self.directory_path = directory_path
        self.namespaces = {'tei': 'http://www.tei-c.org/ns/1.0'}

    def extract_text_from_xml(self, file_path):
        """
        단일 XML 파일에서 본문 텍스트(산문 p, 운문 l)를 추출하여 문장 리스트로 반환
        """
        try:
            tree = ET.parse(file_path)
            root = tree.getroot()
            
            extracted_text = []
            # TEI 형식의 본문 텍스트 탐색
            for text_node in root.findall('.//tei:p', self.namespaces):
                text = "".join(text_node.itertext()).strip()
                if text: extracted_text.append(text)
                
            for line_node in root.findall('.//tei:l', self.namespaces):
                text = "".join(line_node.itertext()).strip()
                if text: extracted_text.append(text)
                
            return extracted_text
        except Exception:
            return []

    def load_all_data(self, limit=None):
        """
        지정된 디렉토리 내의 XML 파일들을 읽어 전체 말뭉치(Corpus) 생성
        """
        if not os.path.exists(self.directory_path):
            return []

        xml_files = glob.glob(os.path.join(self.directory_path, "**/*.xml"), recursive=True)
        if not xml_files:
            return []

        full_corpus = []
        
        file_limit = limit if limit is not None else len(xml_files)
        
        for i, file in enumerate(xml_files[:file_limit]):
            sentences = self.extract_text_from_xml(file)
            if sentences:
                full_corpus.extend(sentences)
        return full_corpus

# --- Data Generator for Memory-Efficient Training ---

class OGLDataGenerator(tf.keras.utils.Sequence):
    """
    Keras Sequence를 상속받아 대용량 학습 데이터를 배치 단위로 생성하는 클래스.
    메모리 사용량을 최소화하여 OOM(Out of Memory) 오류를 방지합니다.
    """
    def __init__(self, corpus, tokenizer, max_len, total_words, batch_size=64):
        self.corpus = corpus
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.total_words = total_words
        self.batch_size = batch_size
        self.input_sequences = self._create_sequences()

    def _create_sequences(self):
        sequences = []
        for line in self.corpus:
            token_list = self.tokenizer.texts_to_sequences([line])[0]
            for i in range(1, len(token_list)):
                n_gram_sequence = token_list[:i+1]
                sequences.append(n_gram_sequence)
        return sequences

    def __len__(self):
        """ 한 에포크 당 스텝(배치) 수 """
        return math.ceil(len(self.input_sequences) / self.batch_size)

    def __getitem__(self, idx):
        """ 배치 단위로 데이터를 생성하여 반환 """
        batch_sequences = self.input_sequences[idx * self.batch_size:(idx + 1) * self.batch_size]
        
        padded_sequences = pad_sequences(batch_sequences, maxlen=self.max_len, padding='pre')
        
        X = padded_sequences[:, :-1]
        y = padded_sequences[:, -1]
        
        y = to_categorical(y, num_classes=self.total_words)
        
        return X, y

class OGLLearningModule:
    """
    추출된 텍스트를 기반으로 LSTM 모델을 학습하고 텍스트를 생성하는 엔진 클래스
    """
    def __init__(self):
        self.tokenizer = Tokenizer(num_words=20000, filters='!"#$%&()*+,-./:;<=>?@[\]^_`{|}~\t\n', oov_token="<OOV>")
        self.max_len = 0
        self.model = None
        self.total_words = 0

    def prepare_tokenizer(self, corpus):
        """
        데이터 제너레이터 사용을 위해, 토크나이저를 맞추고 max_len을 계산합니다.
        """
        if not corpus:
            raise ValueError("학습할 말뭉치가 비어 있습니다. 데이터 경로를 확인하세요.")

        print("[System] 토크나이저 피팅 및 max_len 계산 중...")
        self.tokenizer.fit_on_texts(corpus)
        self.total_words = len(self.tokenizer.word_index) + 1
        
        max_len = 0
        for line in corpus:
            token_list = self.tokenizer.texts_to_sequences([line])[0]
            if len(token_list) > max_len:
                max_len = len(token_list)
        self.max_len = max_len
        
        if self.max_len <= 1:
            raise ValueError("유효한 시퀀스를 만들 수 있는 문장이 없습니다. (max_len <= 1)")
        
        print(f"[System] 토크나이저 준비 완료. Total words: {self.total_words}, Max len: {self.max_len}")

    def build_model(self, embedding_dim=100, lstm_units=150):
        """
        LSTM 모델 구조 정의
        """
        self.model = Sequential([
            Input(shape=(self.max_len - 1,), dtype='int32'),
            Embedding(input_dim=self.total_words, output_dim=embedding_dim),
            LSTM(lstm_units, return_sequences=True),
            Dropout(0.2),
            LSTM(lstm_units // 2),
            Dense(self.total_words, activation='softmax')
        ])
        
        self.model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
        return self.model

    def train(self, data_generator, epochs=50):
        """
        모델 학습 실행 (데이터 제너레이터 사용)
        """
        self.model.fit(data_generator, epochs=epochs, verbose=1)

    def save_model(self, folder_path="ogl_model"):
        """
        모델, 토크나이저, 설정을 저장
        """
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        
        model_path = os.path.join(folder_path, "saved_model.keras")
        self.model.save(model_path)
        
        tokenizer_path = os.path.join(folder_path, "tokenizer.pickle")
        with open(tokenizer_path, 'wb') as handle:
            pickle.dump(self.tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
            
        config_path = os.path.join(folder_path, "config.json")
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump({'max_len': self.max_len, 'total_words': self.total_words}, f)
            
        print(f"[System] OGL 모델 및 설정이 '{folder_path}'에 저장되었습니다.")

    def load_model(self, folder_path="ogl_model"):
        """
        저장된 모델 및 설정을 로드
        """
        model_path = os.path.join(folder_path, "saved_model.keras")
        self.model = tf.keras.models.load_model(model_path)
        
        tokenizer_path = os.path.join(folder_path, "tokenizer.pickle")
        with open(tokenizer_path, 'rb') as handle:
            self.tokenizer = pickle.load(handle)
            
        config_path = os.path.join(folder_path, "config.json")
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
            self.max_len = config['max_len']
            self.total_words = config['total_words']
        print(f"[System] OGL 모델 및 설정이 '{folder_path}'에서 로드되었습니다.")

    def generate_response(self, seed_text, next_words=10, temperature=1.0):
        if self.model is None:
            return "모델이 학습되지 않았습니다."
        
        if self.total_words == 0:
            return "[Error] 모델의 단어 사전이 비어있습니다. 학습이 올바르게 완료되었는지 확인해주세요."

        for _ in range(next_words):
            token_list = self.tokenizer.texts_to_sequences([seed_text])[0]
            token_list = pad_sequences([token_list], maxlen=self.max_len - 1, padding='pre')
            
            predictions = self.model.predict(token_list, verbose=0)[0]
            
            predictions = np.log(predictions + 1e-7) / temperature
            exp_preds = np.exp(predictions)
            predictions = exp_preds / np.sum(exp_preds)
            
            predicted_idx = np.random.choice(range(self.total_words), p=predictions)
            
            output_word = ""
            for word, index in self.tokenizer.word_index.items():
                if index == predicted_idx:
                    output_word = word
                    break
            
            if not output_word:
                break
                
            seed_text += " " + output_word
            
        return seed_text
