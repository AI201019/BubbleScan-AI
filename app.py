import streamlit as st
from PIL import Image
from predictor import predict_image
import time

from utils import analyze_image

st.set_page_config(
    page_title="BubbleScan AI",
    page_icon="🫧",
    layout="centered"
)

st.markdown("""
<style>

#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
header {visibility:hidden;}

.title{
    text-align:center;
    font-size:60px;
    font-weight:bold;
    color:#1976D2;
}

.subtitle{
    text-align:center;
    color:gray;
    font-size:24px;
}

.description{
    text-align:center;
    font-size:18px;
}

.result-positive{
    text-align:center;
    padding:20px;
    border-radius:15px;
    background-color:#D4EDDA;
    color:#155724;
    font-size:30px;
    font-weight:bold;
}

.result-negative{
    text-align:center;
    padding:20px;
    border-radius:15px;
    background-color:#F8D7DA;
    color:#721C24;
    font-size:30px;
    font-weight:bold;
}

.confidence{
    text-align:center;
    font-size:24px;
}

</style>
""", unsafe_allow_html=True)

st.markdown("<div class='title'>🫧 BubbleScan AI</div>", unsafe_allow_html=True)

st.markdown("<div class='subtitle'>Welcome!</div>", unsafe_allow_html=True)

st.markdown(
"""
<div class='description'>
Scan your bubbling sample to receive your result.
</div>
""",
unsafe_allow_html=True
)

st.write("")
st.write("")

uploaded_file = st.file_uploader(
    "Upload a bubbling sample",
    type=["jpg","jpeg","png","heic"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Sample",
        use_container_width=True
    )

    with st.spinner("Analyzing sample..."):

        time.sleep(2)

        results = analyze_image(image)

    # -----------------------------
    # Placeholder AI prediction
    # Replace this later with model.predict(...)
    # -----------------------------

    prediction, confidence = predict_image(image)

    st.write("")

    if prediction == "POSITIVE":

        st.markdown(
            """
            <div class='result-positive'>
            ✅ POSITIVE
            </div>
            """,
            unsafe_allow_html=True
        )

        st.success("Your sample has been identified.")

    else:

        st.markdown(
            """
            <div class='result-negative'>
            ❌ NEGATIVE
            </div>
            """,
            unsafe_allow_html=True
        )

        st.info("No sample detected.")

    st.markdown(
        f"""
        <div class='confidence'>
        Confidence: <b>{confidence:.1f}%</b>
        </div>
        """,
        unsafe_allow_html=True
    )

    with st.expander("View Detailed Analysis"):

        st.image(
            results["processed_image"],
            caption="Detected Bubbles",
            use_container_width=True
        )

        st.write("Bubble Count:", results["bubble_count"])
        st.write("Average Bubble Size:", round(results["average_size"], 2))
        st.write("Largest Bubble:", round(results["largest_bubble"], 2))
        st.write("Smallest Bubble:", round(results["smallest_bubble"], 2))
        st.write("Total Bubble Area:", round(results["total_area"], 2))