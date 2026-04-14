import streamlit as st
from transformers import pipeline
import os

# 1. Page Configuration
st.set_page_config(page_title="Clickbait Detector", page_icon="📰")
st.title("🚨 Clickbait or Real News?")
st.write("Paste a headline below to see if the AI thinks it is clickbait.")

# 2. Load the Model (Cached so it only loads once)
@st.cache_resource
def load_model():
    # This looks for the folder your train.py script is currently building
    return pipeline("text-classification", model="./my_clickbait_model")

# 3. Safety Check
# If you run this app before training finishes, it will let you know!
if not os.path.exists("./my_clickbait_model"):
    st.warning("⏳ Model not found! Please wait for `train.py` to finish training and saving.")
else:
    classifier = load_model()

    # 4. The User Interface
    user_input = st.text_input("Enter an article title or YouTube video name:")
    
    if st.button("Analyze Headline"):
        if user_input:
            # 5. Run the AI Prediction
            result = classifier(user_input)[0]
            label = result['label']
            confidence = result['score']

            # 6. Display the Results
            # Remember: Label 1 was our clickbait dataset, Label 0 was tech news
            if label == "LABEL_1":
                st.error(f"🛑 **CLICKBAIT DETECTED!** (Confidence: {confidence:.1%})")
            else:
                st.success(f"✅ **LOOKS LIKE REAL NEWS.** (Confidence: {confidence:.1%})")
        else:
            st.info("Please enter a headline first.")