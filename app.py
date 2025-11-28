import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

# 이미지 크기 (훈련 때와 동일해야 함)
IMG_ROWS, IMG_COLS = 120, 120

# 클래스 이름 (훈련 코드에서 사용한 classes 리스트와 순서 동일)
CLASS_NAMES = ["Kirmizi_Pistachio", "Siirt_Pistachio"]

# 모델 로드 (경로는 네가 저장한 위치에 맞게 수정)
# 예: /content/model/pistachio_model.keras
MODEL_PATH = "/home/ubuntu/vscode/streamlit/model/pistachio_model_v12.keras"
model = load_model(MODEL_PATH)

# Streamlit 기본 설정
st.set_page_config(page_title="AI Image Classifier", layout="wide")

st.title("AI Image Classifier")

# 레이아웃: 왼쪽 업로드 / 오른쪽 이미지
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Load image")
    uploaded_file = st.file_uploader(
        "피스타치오 이미지를 업로드하세요",
        type=["jpg", "jpeg", "png"]
    )

with col2:
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Input image", use_container_width=True)
    else:
        st.write("이미지를 업로드하면 여기 표시됩니다.")

st.markdown("---")
st.subheader("Classification result")

if uploaded_file is not None:
    # ===== 전처리 (훈련 때와 동일한 방식) =====
    img_resized = image.resize((IMG_COLS, IMG_ROWS))
    x = np.array(img_resized, dtype="float32") / 255.0
    x = np.expand_dims(x, axis=0)  # (1, 120, 120, 3)

    # ===== 예측 =====
    pred = model.predict(x)[0][0]  # sigmoid 출력 하나
    # label 0: Kirmizi, label 1: Siirt
    if pred >= 0.5:
        pred_idx = 1
        prob = pred
    else:
        pred_idx = 0
        prob = 1 - pred

    pred_class = CLASS_NAMES[pred_idx]

    # 화면 출력 (사진 예시처럼 Top 1만)
    st.write(f"1. **{pred_class}** ({prob:.2f})")
else:
    st.write("아직 이미지가 업로드되지 않았습니다.")
