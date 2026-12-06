import streamlit as st
from PIL import Image
import json

from src.pipeline import load_resources, predict

st.set_page_config(page_title="MediScan", page_icon="💊", layout="centered")

st.markdown(
    """
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button { background-color: #0d6efd; color: white; border-radius: 8px; height: 50px; font-size: 18px; }
    .result-box { padding: 20px; border-radius: 10px; background-color: white; box-shadow: 0 4px 6px rgba(0,0,0,0.1); margin-top: 20px; }
    .result-title { font-size: 28px; font-weight: bold; color: #0d6efd; margin-bottom: 10px; }
    .result-item { font-size: 20px; margin: 10px 0; color: #333; }
    .abstain-box { padding: 20px; border-radius: 10px; background-color: #fff3cd; border-left: 6px solid #ffc107; }
    .abstain-title { font-size: 24px; font-weight: bold; color: #856404; }
    </style>
""",
    unsafe_allow_html=True,
)

st.title("💊 MediScan")
st.markdown("Upload the **front** and **back** of a medicine package to identify it safely.")

@st.cache_resource
def get_models():
    return load_resources()

cfg, ref_db, brand_db, vis_emb, vis_ids, comp_db = get_models()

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

if st.button("Analyze Medicine", use_container_width=True):
    if not front_file and not back_file:
        st.warning("Please upload at least one image.")
    else:
        with st.spinner("Analyzing packaging..."):
            front_img = Image.open(front_file).convert("RGB") if front_file else None
            back_img = Image.open(back_file).convert("RGB") if back_file else None

            result = predict(
                img_A=front_img,
                img_B=back_img,
                cfg=cfg,
                ref_db=ref_db,
                brand_db=brand_db,
                vis_embeddings=vis_emb,
                vis_strip_ids=vis_ids,
                comp_db=comp_db,
            )

        status = result.get("status", "error")

        # --- THE UI FIX: Only show green if status is success ---
        if status == "success":
            st.success("Analysis Complete")
            st.markdown(
                f"""
                <div class="result-box">
                    <div class="result-title">{result["brand"]}</div>
                    <div class="result-item"><b>Use case:</b> {result["use_case"]}</div>
                    <div class="result-item"><b>Confidence:</b> {result["confidence"]:.2f}</div>
                    <div class="result-item"><b>Brand source:</b> {result.get("brand_source") or "—"}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="abstain-box">
                    <div class="abstain-title">⚠️ Not confident enough</div>
                    <p><b>Reason:</b> {result.get("abstain_reason") or "unknown"}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.subheader("Composition & uses")
        comp_col, uses_col = st.columns(2)
        with comp_col:
            st.write("**Ingredients**")
            st.write(result.get("composition") or ["—"])
        with uses_col:
            st.write("**Uses**")
            st.json(result.get("uses") or {})
        
        if result.get("strengths"):
            st.write("**Strengths as printed:**")
            st.json(result["strengths"])
        if result.get("use_cases"):
            st.write("**All use cases (union of per-ingredient usage):**")
            st.write(result["use_cases"])
        if result.get("other_possible_actives"):
            st.warning(f"Other ingredients may be present: {result['other_possible_actives']}")
        if result.get("unsupported_ingredients"):
            st.warning(f"Recognised but not supported yet: {result['unsupported_ingredients']}")

        warnings = result.get("warnings") or []
        if warnings:
            with st.expander(f"⚠️ Warnings ({len(warnings)})", expanded=False):
                for w in warnings:
                    st.write(f"- {w}")

        # Expanders for debugging
        text_data = result.get("text") or {}
        evidence = result.get("evidence") or {}
        tb_evidence = evidence.get("text_branch") or {}

        with st.expander(f"🔤 Text branch — ingredients_found={text_data.get('ingredients_found')}", expanded=False):
            st.write("**Ingredients matched:**", text_data.get("ingredients") or ["—"])
            if tb_evidence.get("resolved"):
                st.write("**Resolved categories:**")
                st.json(tb_evidence["resolved"])
            if tb_evidence.get("text_confidence") is not None:
                st.metric("Text confidence", f"{tb_evidence['text_confidence']:.3f}")

        vis_data = result.get("vision") or {}
        with st.expander(f"👁️ Vision branch — predicted={vis_data.get('predicted_brand')} (accepted={vis_data.get('accepted')})", expanded=False):
            vc1, vc2, vc3 = st.columns(3)
            vc1.metric("Similarity", f"{vis_data.get('similarity')}")
            vc2.metric("Margin", f"{vis_data.get('margin')}")
            vc3.metric("Confidence", f"{vis_data.get('confidence')}")
            if vis_data.get("reject_reason"):
                st.warning(f"Rejected: {vis_data['reject_reason']}")
            if vis_data.get("top_k"):
                st.write("**Top candidates:**")
                st.table([{"rank": i+1, "brand": b, "confidence": c} for i, (b, c) in enumerate(vis_data["top_k"])])

        with st.expander("🧾 Raw result JSON", expanded=False):
            st.code(json.dumps(result, indent=2, default=str), language="json")

        st.info("⚠️ This is an identification aid. Always verify with a pharmacist before taking any medication.")
