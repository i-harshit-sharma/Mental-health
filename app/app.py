import streamlit as st
import joblib
import json
import os

# --- App Config ---
st.set_page_config(page_title="Reddit Post Classifier", page_icon="🧠", layout="centered")
st.title("🧠 Reddit Post Classifier")
st.markdown("### Predict the Subreddit Category of a Post")


# --- Sidebar ---
st.sidebar.header("🎯 Demo & Model Selection")

# Load demo posts
with open("demo_data/demo_posts.json", "r") as f:
    demo_posts = json.load(f)

# --- Model Choice ---
model_choice = st.sidebar.selectbox(
    "Choose Model",
    ["SVM", "Logistic Regression", "Naive Bayes"]
)

# Display team info
st.sidebar.markdown("---")
st.sidebar.write("👨‍💻 Team: CookedCoders")
st.sidebar.write("~Aditya, Harshit, Aman")
st.sidebar.write(f"🧩 Selected Model: {model_choice}")

# --- Demo post selector ---
selected_post = st.sidebar.selectbox(
    "Select a demo post:", [post["title"] for post in demo_posts]
)
demo_text = next(post["content"] for post in demo_posts if post["title"] == selected_post)

# --- Load the chosen model ---
if model_choice == "SVM":
    MODEL_PATH = os.path.join("models", "svm", "svm_model.pkl")
    VECTORIZER_PATH = os.path.join("models", "svm", "tfidf_vectorizer_svm.pkl")
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    selector = None

elif model_choice == "Logistic Regression":
    MODEL_PATH = os.path.join("models", "logistic_regression", "lr_model.joblib")
    VECTORIZER_PATH = os.path.join("models", "logistic_regression", "reddit_lr_tfidf_vectorizer.joblib")
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    selector = None

else:  # Naive Bayes
    MODEL_PATH = os.path.join("models", "naive_bayes", "complement_nb_model.joblib")
    VECTORIZER_PATH = os.path.join("models", "naive_bayes", "tfidf_vectorizer_nb.pkl")
    SELECTOR_PATH = os.path.join("models", "naive_bayes", "chi2_selector.pkl")
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    selector = joblib.load(SELECTOR_PATH)

# --- User Input Section ---
st.header("✍️ Enter a Reddit Post")
title = st.text_input("Post Title", value=selected_post)
content = st.text_area("Post Content", value=demo_text, height=200)

# --- Prediction Logic ---
if st.button("🔍 Predict Subreddit"):
    if content.strip():
        text = title + " " + content
        X_tfidf = vectorizer.transform([text])

        # If selector (Naive Bayes) is used, transform further
        if selector is not None:
            X_tfidf = selector.transform(X_tfidf)

        prediction = model.predict(X_tfidf)[0]
        st.success(f"**Predicted Subreddit:** {prediction}")
        # st.balloons()
    else:
        st.warning("Please enter some content to classify!")
# --- Custom CSS to change cursor for dropdown/selectbox ---
st.markdown(
    """
    <style>
    /* Apply to dropdowns and select boxes */
    div[data-baseweb="select"] {
        cursor: pointer !important;
    }

    /* Also change cursor for clickable options */
    div[role="listbox"] > div {
        cursor: pointer !important;
    }

    /* Optional: make sidebar selectbox also pointer */
    section[data-testid="stSidebar"] div[data-baseweb="select"] {
        cursor: pointer !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# --- Footer ---
st.markdown("---")
st.caption("Built with ❤️ using Streamlit & Multiple ML Models")































# import streamlit as st
# import joblib
# import json
# import os
# import numpy as np
# import tensorflow as tf

# # --- App Config ---
# st.set_page_config(page_title="Reddit Post Classifier", page_icon="🧠", layout="centered")
# st.title("🧠 Reddit Post Classifier")
# st.markdown("### Predict the Subreddit Category of a Post")

# # --- Sidebar ---
# st.sidebar.header("🎯 Demo & Model Selection")

# # Load demo posts
# with open("demo_data/demo_posts.json", "r") as f:
#     demo_posts = json.load(f)

# # --- Model Choice ---
# model_choice = st.sidebar.selectbox(
#     "Choose Model",
#     ["SVM", "Logistic Regression", "Naive Bayes", "LSTM", "BiLSTM"]
# )

# # Display team info
# st.sidebar.markdown("---")
# st.sidebar.write("👨‍💻 Team: MindMiners")
# st.sidebar.write(f"🧩 Selected Model: {model_choice}")

# # --- Demo post selector ---
# selected_post = st.sidebar.selectbox(
#     "Select a demo post:", [post["title"] for post in demo_posts]
# )
# demo_text = next(post["content"] for post in demo_posts if post["title"] == selected_post)

# # --- Load model based on selection ---
# model, vectorizer, selector = None, None, None
# tokenizer, label_encoder = None, None

# if model_choice == "SVM":
#     MODEL_PATH = os.path.join("models", "svm", "svm_model.pkl")
#     VECTORIZER_PATH = os.path.join("models", "svm", "tfidf_vectorizer_svm.pkl")
#     model = joblib.load(MODEL_PATH)
#     vectorizer = joblib.load(VECTORIZER_PATH)

# elif model_choice == "Logistic Regression":
#     MODEL_PATH = os.path.join("models", "logistic_regression", "lr_model.joblib")
#     VECTORIZER_PATH = os.path.join("models", "logistic_regression", "reddit_lr_tfidf_vectorizer.joblib")
#     model = joblib.load(MODEL_PATH)
#     vectorizer = joblib.load(VECTORIZER_PATH)

# elif model_choice == "Naive Bayes":
#     MODEL_PATH = os.path.join("models", "naive_bayes", "complement_nb_model.joblib")
#     VECTORIZER_PATH = os.path.join("models", "naive_bayes", "tfidf_vectorizer_nb.pkl")
#     SELECTOR_PATH = os.path.join("models", "naive_bayes", "chi2_selector.pkl")
#     model = joblib.load(MODEL_PATH)
#     vectorizer = joblib.load(VECTORIZER_PATH)
#     selector = joblib.load(SELECTOR_PATH)

# elif model_choice == "LSTM":
#     MODEL_PATH = os.path.join("models", "lstm", "reddit_lstm_model.keras")
#     TOKENIZER_PATH = os.path.join("models", "lstm", "reddit_tokenizer_lstm.joblib")
#     LABEL_ENCODER_PATH = os.path.join("models", "lstm", "reddit_label_encoder_lstm.joblib")

#     model = tf.keras.models.load_model(MODEL_PATH)
#     tokenizer = joblib.load(TOKENIZER_PATH)
#     label_encoder = joblib.load(LABEL_ENCODER_PATH)

# elif model_choice == "BiLSTM":
#     MODEL_PATH = os.path.join("models", "bilstm", "reddit_bilstm_model.keras")
#     TOKENIZER_PATH = os.path.join("models", "bilstm", "tokenizer_bilstm.pkl")
#     LABEL_ENCODER_PATH = os.path.join("models", "bilstm", "label_encoder_bilstm.pkl")

#     model = tf.keras.models.load_model(MODEL_PATH)
#     tokenizer = joblib.load(TOKENIZER_PATH)
#     label_encoder = joblib.load(LABEL_ENCODER_PATH)

# # --- User Input Section ---
# st.header("✍️ Enter a Reddit Post")
# title = st.text_input("Post Title", value=selected_post)
# content = st.text_area("Post Content", value=demo_text, height=200)

# # --- Prediction Logic ---
# if st.button("🔍 Predict Subreddit"):
#     if content.strip():
#         text = title + " " + content

#         if model_choice in ["SVM", "Logistic Regression", "Naive Bayes"]:
#             X_tfidf = vectorizer.transform([text])
#             if selector is not None:
#                 X_tfidf = selector.transform(X_tfidf)
#             prediction = model.predict(X_tfidf)[0]

#         elif model_choice in ["LSTM", "BiLSTM"]:
#             seq = tokenizer.texts_to_sequences([text])
#             padded = tf.keras.preprocessing.sequence.pad_sequences(seq, maxlen=200)
#             pred = model.predict(padded)
#             label = np.argmax(pred, axis=1)
#             prediction = label_encoder.inverse_transform(label)[0]

#         st.success(f"**Predicted Subreddit:** {prediction}")
#         st.balloons()
#     else:
#         st.warning("Please enter some content to classify!")

# # --- Custom CSS to change cursor for dropdown/selectbox ---
# st.markdown(
#     """
#     <style>
#     div[data-baseweb="select"], div[role="listbox"] > div {
#         cursor: pointer !important;
#     }
#     section[data-testid="stSidebar"] div[data-baseweb="select"] {
#         cursor: pointer !important;
#     }
#     </style>
#     """,
#     unsafe_allow_html=True
# )

# # --- Footer ---
# st.markdown("---")
# st.caption("Built with ❤️ using Streamlit & Multiple ML Models")
