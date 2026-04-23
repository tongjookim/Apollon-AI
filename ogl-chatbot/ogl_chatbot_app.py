import os
import argparse
from apollon_intelligent_engine import ApollonIntelligentEngine

class OGLChatbotApp:
    """
    Apollon: OGL 모델을 사용하여 고전의 지혜를 전하는 챗봇 인터페이스
    """
    def __init__(self, engine, name="Apollon"):
        self.engine = engine
        self.name = name
        self.is_running = True

    def display_welcome(self):
        print()
        print("="*60)
        print(f"   {self.name}: The Delphic Oracle of the Self-Contained World")
        print("   - 외부 API 없이, 자체 규칙과 대화 기록으로 발전하는 챗봇 -")
        print("="*60)
        print("명령어: 'exit' 또는 'quit' 입력 시 종료")
        print("대화가 마음에 들지 않으면, 자유롭게 의견을 말씀해주세요.")
        print("모든 대화는 Apollon의 성장을 위해 conversation_log.txt에 기록됩니다.")
        print("-"*60)

    def start_chat(self):
        self.display_welcome()
        
        while self.is_running:
            print()
            user_input = input("[User]: ").strip()

            if user_input.lower() in ['exit', 'quit', '종료', 'q']:
                print()
                print(f"[{self.name}]: 'Cognosce te ipsum'. 대화를 종료합니다.")
                self.is_running = False
                break

            if not user_input:
                continue

            try:
                # 지능형 엔진을 통해 신탁 생성
                response_data = self.engine.get_prophecy(user_input)

                # 사용자에게 최종 신탁을 보여줌
                print(f"[{self.name}]: {response_data['prophecy']}")
                # 사용자의 이해를 돕기 위해 생성된 키워드를 보여줄 수도 있습니다.
                print(f"(Psst... 생성된 키워드는 [{response_data['keywords']}] 입니다.)")

            except Exception as e:
                print()
                print(f"[Error]: 신탁을 전달하는 중 오류가 발생했습니다: {e}")

def main():
    """
    챗봇 애플리케이션의 메인 실행 함수.
    """
    parser = argparse.ArgumentParser(description="Apollon, the Delphic Oracle Chatbot.")
    parser.add_argument("--train", action="store_true", help="모델을 재학습합니다.")
    parser.add_argument("--epochs", type=int, default=50, help="학습할 에포크 수를 지정합니다.")
    parser.add_argument("--data_path", type=str, default="/root/data/OGL_Greek_Texts/First1KGreek/volume_xml", help="학습 데이터셋 경로를 지정합니다.")
    parser.add_argument("--batch_size", type=int, default=128, help="학습 배치 사이즈를 지정합니다.")
    parser.add_argument("--limit_data", type=int, default=None, help="학습에 사용할 데이터 파일의 최대 개수를 지정합니다.")
    parser.add_argument("--embedding_dim", type=int, default=100, help="임베딩 레이어의 차원을 지정합니다.")
    parser.add_argument("--lstm_units", type=int, default=150, help="LSTM 레이어의 유닛 수를 지정합니다.")
    args = parser.parse_args()

    model_directory = "ogl_model_v1"

    if args.train:
        print("="*60)
        print("[System] 모델 재학습 모드를 시작합니다.")
        print("="*60)

        if args.epochs < 10:
            print(f"[System] 지정된 에포크({args.epochs})가 너무 작습니다. 최소 에포크 10으로 상향 조정합니다.")
            args.epochs = 10

        engine = ApollonIntelligentEngine(model_path=model_directory)
        engine.start_training(
            epochs=args.epochs, 
            data_path=args.data_path, 
            batch_size=args.batch_size, 
            limit_data=args.limit_data, 
            embedding_dim=args.embedding_dim, 
            lstm_units=args.lstm_units
        )
        print("="*60)
        print("[System] 모델 재학습이 완료되었습니다. 챗봇을 시작합니다.")
        print("="*60)
    
    # 모델 존재 여부 확인 (학습 후 또는 일반 시작)
    if not os.path.exists(model_directory):
        print("-"*60)
        print(f"[오류] 모델 파일 '{model_directory}'을 찾을 수 없습니다.")
        print("앱을 실행하기 전에, 먼저 '--train' 인자를 사용하여 모델을 학습시켜주세요.")
        print("예시: python -m ogl_chatbot_app --train --epochs 100")
        print("-"*60)
        return

    # Pass the correct path to the engine
    engine = ApollonIntelligentEngine(model_path=model_directory)

    app = OGLChatbotApp(engine, name="Apollon")
    app.start_chat()

if __name__ == "__main__":
    main()
