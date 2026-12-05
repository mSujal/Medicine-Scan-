import streamlit as st
from PIL import Image

from src.pipeline import load_resources, predict

# Page config
st.set_page_config(page_title="MediScan", page_icon="💊", layout="centered")

# Custom CSS for a clean look
st.markdown(
    """
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button { background-color: #0d6efd; color: white; border-radius: 8px; height: 50px; font-size: 18px; }
    .result-box { padding: 20px; border-radius: 10px; background-color: white; box-shadow: 0 4px 6px rgba(0,0,0,0.1); margin-top: 20px; }
    .result-title { font-size: 28px; font-weight: bold; color: #0d6efd; margin-bottom: 10px; }
    .result-item { font-size: 20px; margin: 10px 0; color: #333; }
    </style>
""",
    unsafe_allow_html=True,
)

st.title("💊 MediScan")
st.markdown(
    "Upload the **front** and **back** of a medicine package to identify it safely."
)


# Load the heavy models once
@st.cache_resource
def get_models():
    return load_resources()


cfg, ref_db, brand_db, vis_emb, vis_ids = get_models()

# --- UI Layout ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("Front Image")
    front_file = st.file_uploader("Upload Front (Box)", type=["jpg", "jpeg", "png"])
    if front_file:
        st.image(front_file, use_container_width=True)

with col2:
    st.subheader("Back Image")
    back_file = st.file_uploader("Upload Back (Foil/Text)", type=["jpg", "jpeg", "png"])
    if back_file:
        st.image(back_file, use_container_width=True)

st.markdown("---")

# Analyze Button
if st.button("Analyze Medicine", use_container_width=True):
    if not front_file and not back_file:
        st.warning("Please upload at least one image.")
    else:
        with st.spinner("Analyzing packaging..."):
            # Convert files to PIL Images
            front_img = Image.open(front_file).convert("RGB") if front_file else None
            back_img = Image.open(back_file).convert("RGB") if back_file else None

            # Run the pipeline
            result = predict(
                back_img, front_img, cfg, ref_db, brand_db, vis_emb, vis_ids
            )

            # Display Result
            st.success("Analysis Complete!")

            st.markdown(
                f"""
                <div class="result-box">
                    <div class="result-title">Brand: {result["brand"]}</div>
                    <div class="result-item"><b>Composition:</b> {", ".join(result["composition"])}</div>
                    <div class="result-item"><b>Use Case:</b> {result["use_case"]}</div>
                </div>
            """,
                unsafe_allow_html=True,
            )

            st.info(
                "⚠️ This is an identification aid. Always verify with a pharmacist before taking any medication."
            )
