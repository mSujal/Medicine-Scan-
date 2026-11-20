"""MediScan demo (laptop). Run: streamlit run app.py   Dev prototype, not medical advice."""
import time

import streamlit as st
import yaml
from PIL import Image, ImageOps

from src.pipeline import load_resources, predict
from src.ui_text import banner

st.set_page_config(page_title="MediScan", layout="centered")


@st.cache_resource
def _cfg():
    return yaml.safe_load(open("config.yaml"))


@st.cache_resource
def _res():
    return load_resources(_cfg())


def _img(f):
    return None if f is None else ImageOps.exif_transpose(Image.open(f)).convert("RGB")


cfg = _cfg()
_text = cfg.get("text") or {}
exp = _text.get("experimental") or {}

with st.sidebar:
    st.header("Taking the photos")
    st.write("- Back: the brand name and the composition in frame, upright, lit evenly.\n"
             "- Front: the whole pack, filling the frame.\n"
             "- Tilt the pack to avoid glare on foil.")
    st.header("Limits")
    st.write("- It only knows the brands in its dictionary.\n"
             "- A brand is shown only when it is confident; otherwise it says it is not sure.\n"
             "- Ingredients read from the pack are support, not proof of a brand.\n"
             "- Prototype tested on a small set of packs. Not medical advice.")

st.title("MediScan")
st.caption("Identify a medicine from photos of the back and front of its pack. "
           "Not medical advice: check with a pharmacist.")

c1, c2 = st.columns(2)
back_f = c1.file_uploader("Back of pack", type=["jpg", "jpeg", "png"], key="back")
front_f = c2.file_uploader("Front of pack", type=["jpg", "jpeg", "png"], key="front")
if back_f:
    c1.image(back_f, use_container_width=True)
if front_f:
    c2.image(front_f, use_container_width=True)

capture_msgs = []
if back_f and exp.get("capture_guidance"):
    from src.capture_quality import assess_capture
    capture_msgs = assess_capture(_img(back_f), _text.get("capture"))["messages"]
    for m in capture_msgs:
        c1.warning(m)

if st.button("Identify", type="primary"):
    if back_f is None and front_f is None:
        st.info("Upload at least one photo.")
    else:
        with st.spinner("Reading the pack (the back photo can take 10-15 s)..."):
            t0 = time.perf_counter()
            r = predict(_img(front_f), _img(back_f), cfg, res=_res())
            total = time.perf_counter() - t0
        b = banner(r, back_f is not None, front_f is not None, exp, capture_msgs)
        getattr(st, {"success": "success", "warning": "warning", "error": "error"}[b["level"]])(b["title"])
        for tip in b["tips"]:
            st.write("- " + tip)
        if r["ingredients"]:
            st.write("**Ingredients read from the pack:** " + "  ".join(f"`{i}`" for i in r["ingredients"]))
        if r["category"]:
            st.write(f"**Likely purpose:** {r['category']}  _(source: {r['category_source']})_")
        if r["status"] != "abstain" and r["alternatives"]:
            st.write("**Alternatives:** " + ", ".join(f"{n} ({p}%)" for n, p in r["alternatives"]))
        st.caption(f"text score {r['text_top']:.2f} | front score {r['front_top']:.2f} | total {total:.1f}s. "
                   "Scores are heuristic confidences, not calibrated probabilities.")
        with st.expander("Details"):
            st.json(r)