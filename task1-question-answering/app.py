"""Streamlit demo: paste a passage, ask a question, see the answer highlighted in the text.

    pip install streamlit transformers torch pandas
    streamlit run app.py

Needs qa_core.py in the same folder.
"""
import html

import pandas as pd
import streamlit as st

from qa_core import MODELS as ALL_MODELS, answer, load_qa

# ALBERT failed to load in my run, so it is not offered in the app.
MODELS = {k: v for k, v in ALL_MODELS.items() if "ALBERT" not in k}

st.set_page_config(page_title="Extractive QA", page_icon="🔎", layout="wide")

DEFAULT_CONTEXT = (
    "Apollo 11 was the American spaceflight that first landed humans on the Moon. Commander Neil "
    "Armstrong and lunar module pilot Buzz Aldrin landed the Apollo Lunar Module Eagle on July 20, "
    "1969, at 20:17 UTC. Armstrong became the first person to step onto the lunar surface about six "
    "hours later, on July 21 at 02:56 UTC. Michael Collins flew the command module Columbia alone "
    "in lunar orbit while they were on the surface."
)


@st.cache_resource(show_spinner="Loading model...")
def get_model(name):
    return load_qa(name)


with st.sidebar:
    st.header("Settings")
    model_label = st.selectbox("Model", list(MODELS), index=0)
    top_k = st.slider("Candidates to show", 1, 5, 3)
    st.caption("These checkpoints are extractive: the answer is always a span of your passage, "
               "even when the passage does not contain it. Watch the raw score.")

st.title("Question answering with Transformers")
st.write("Paste a passage, ask a question, and the model extracts the answer span.")

context = st.text_area("Passage", DEFAULT_CONTEXT, height=220)
question = st.text_input("Question", "Who flew the command module?")

if st.button("Answer", type="primary") and context.strip() and question.strip():
    tok, model = get_model(MODELS[model_label])
    cands = answer(tok, model, question, context, top_k=max(top_k, 2))
    best = cands[0]

    st.subheader(best["text"] or "(no answer found)")
    st.caption(f"Raw score {best['score']:.1f}. A low score suggests the passage may not contain "
               f"the answer. Relative confidence among the candidates shown: {best['prob']:.0%} "
               f"(it only compares those candidates, so it can be high even when the raw score is low).")

    a, b = best["start"], best["end"]
    marked = (html.escape(context[:a]) + "<mark>" + html.escape(context[a:b]) + "</mark>"
              + html.escape(context[b:]))
    st.markdown(f"<div style='line-height:1.7'>{marked}</div>", unsafe_allow_html=True)

    if top_k > 1:
        st.write("Other candidates")
        st.dataframe(pd.DataFrame(cands[:top_k])[["text", "score", "prob"]], hide_index=True)