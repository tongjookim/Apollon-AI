import os
from ogl_chatbot_system import OGLLearningModule, OGLParser

# 불필요한 로그 메시지 억제
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

def train_and_save_model():
    """
    데이터를 로드하고, LSTM 모델을 훈련시킨 후, 파일로 저장하는 함수.
    """
    # 1. 데이터 로드
    DATA_PATH = "./data/OGL_Greek_Texts/First1KGreek/data"
    parser = OGLParser(DATA_PATH)
    corpus = parser.load_all_data(limit=20)

    if not corpus:
        print("[Warning] 지정된 경로에서 데이터를 찾지 못했습니다. 기본 말뭉치를 사용합니다.")
        corpus = [
            "In principio erat Verbum, et Verbum erat apud Deum.",
            "Quo usque tandem abutere, Catilina, patientia nostra?",
            "Gallia est omnis divisa in partes tres.",
            "Arma virumque cano, Troiae qui primus ab oris."
        ]

    # 2. 엔진 초기화 및 훈련
    engine = OGLLearningModule()
    print()
    print("[System] 텍스트 데이터를 시퀀스로 변환 중입니다...")
    X, y = engine.prepare_sequences(corpus)
    
    print("[System] LSTM 모델을 구성합니다...")
    engine.build_model()
    
    print()
    print("[System] 모델 훈련을 시작합니다 (Epochs=20, BatchSize=8). 잠시 기다려주세요...")
    # 메모리 부족(OOM) 오류를 방지하기 위해 배치 크기를 8로 줄입니다.
    engine.train(X, y, epochs=20, batch_size=8)

    # 3. 모델 저장
    print()
    print("[System] 훈련된 모델을 'ogl_model_v1'에 저장합니다...")
    engine.save_model("ogl_model_v1")
    print()
    print("[Success] 모델 훈련 및 저장이 완료되었습니다. 이제 ogl_chatbot_app.py를 실행할 수 있습니다.")

if __name__ == "__main__":
    train_and_save_model()
