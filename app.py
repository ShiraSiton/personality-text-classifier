
import streamlit as st
from predict import predict_category

# Page configuration
st.set_page_config(
    page_title="Personality Text Classifier",
    page_icon="✨",
    layout="centered"
)

# Page title
st.title("✨ Personality Text Classifier")

st.write(
    "Discover which creative archetype best matches your text!"
)

st.caption(
    "This is a creative text classification demo, "
    "not a scientifically validated personality assessment."
)

# Images for each category
category_images = {
    "Scientist": "images/scientist.jpg",
    "Artist": "images/artist.jpg",
    "Adventurer": "images/adventurer.jpg",
    "Dreamer": "images/dreamer.jpg"
}

# Category descriptions
descriptions = {
    "Scientist": "Curious, analytical, and always eager to learn more. 🔬",
    "Artist": "Creative, imaginative, and full of inspiration. 🎨",
    "Adventurer": "Explorative, energetic, and always ready for something new. 🧭",
    "Dreamer": "Imaginative, thoughtful, and full of wonderful ideas. 🌙"
}

# Text input
text = st.text_area(
    "Enter a sentence:",
    placeholder="I love exploring new places and discovering new things..."
)

# Classification
if st.button("✨ Classify Text", key="classify_button"):

    if text.strip():

        result = predict_category(text)

        st.subheader("✨ Your Result")

        # Two-column result layout
        col1, col2 = st.columns([1, 1.5])

        with col1:
            st.image(
                category_images[result["category"]],
                width=350
            )

        with col2:
            st.markdown(f"## {result['category']}")

            st.write(descriptions[result["category"]])

            confidence = result["confidence"]

            st.markdown(
                f"**Confidence: {confidence:.2%}**"
            )

            st.progress(confidence)

    else:
        st.warning("Please enter some text first.")
