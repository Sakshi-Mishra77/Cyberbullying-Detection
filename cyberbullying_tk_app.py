import re
import string
import tkinter as tk
from tkinter import messagebox

import joblib
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


TWITTER_CLASS_NAMES = {
    0: "Hate Speech",
    1: "Offensive Language",
    2: "Neither (Safe)",
}

KAGGLE_LABELS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]

PRESERVE_WORDS = {
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
    "no",
    "not",
    "nor",
    "never",
    "none",
    "nobody",
    "nothing",
    "nowhere",
}

stop_words = set(ENGLISH_STOP_WORDS) - PRESERVE_WORDS


def clean_social_media_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"\brt\b", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    text = " ".join(word for word in text.split() if word not in stop_words)
    return text.strip()


try:
    log_model = joblib.load("twitter_lr_model.pkl")
    vectorizer = joblib.load("twitter_vectorizer.pkl")
    best_model = joblib.load("best_kaggle_model.pkl")
    vectorizer_kaggle = joblib.load("kaggle_vectorizer.pkl")
except Exception as exc:
    messagebox.showerror("Model Load Error", f"Could not load saved model files:\n\n{exc}")
    raise


def analyze_text():
    input_text = text_input.get("1.0", tk.END).strip()
    if not input_text:
        messagebox.showwarning("Input Error", "Please enter some text to analyze.")
        return

    cleaned_twitter_text = clean_social_media_text(input_text)
    vec_twitter = vectorizer.transform([cleaned_twitter_text])
    twitter_pred = log_model.predict(vec_twitter)[0]
    twit_result = TWITTER_CLASS_NAMES.get(twitter_pred, str(twitter_pred))
    twitter_color = "red" if twitter_pred == 0 else "orange" if twitter_pred == 1 else "green"
    lbl_twitter_result.config(text=twit_result, fg=twitter_color)

    vec_kaggle = vectorizer_kaggle.transform([input_text])
    kaggle_preds = best_model.predict(vec_kaggle)[0]
    flagged_labels = [
        label.upper()
        for label, prediction in zip(KAGGLE_LABELS, kaggle_preds)
        if prediction == 1
    ]

    if flagged_labels:
        lbl_kaggle_result.config(text=" | ".join(flagged_labels), fg="red")
    else:
        lbl_kaggle_result.config(text="Safe: No toxicity detected.", fg="green")


root = tk.Tk()
root.title("Cyberbullying Detection System")
root.geometry("650x550")
root.configure(padx=20, pady=20)

tk.Label(root, text="Cyberbullying Detection Tool", font=("Helvetica", 16, "bold")).pack(
    pady=(0, 10)
)
tk.Label(
    root,
    text="Type a message below to test for hate speech and toxicity.",
    font=("Helvetica", 10),
).pack(pady=(0, 10))
tk.Label(
    root,
    text="Using trained Twitter and Kaggle Logistic Regression models",
    font=("Helvetica", 9, "italic"),
    fg="blue",
).pack(pady=(0, 10))

text_input = tk.Text(
    root,
    height=5,
    width=60,
    font=("Helvetica", 11),
    relief="groove",
    borderwidth=2,
)
text_input.pack(pady=10)

tk.Button(
    root,
    text="Analyze Text",
    font=("Helvetica", 12, "bold"),
    bg="#4CAF50",
    fg="white",
    command=analyze_text,
).pack(pady=15)

frame_results = tk.Frame(root, relief="ridge", borderwidth=2, padx=10, pady=10)
frame_results.pack(fill="x", pady=10)

tk.Label(
    frame_results,
    text="Twitter Model (Slang/Informal Context):",
    font=("Helvetica", 10, "bold"),
).pack(anchor="w")
lbl_twitter_result = tk.Label(frame_results, text="--", font=("Helvetica", 12))
lbl_twitter_result.pack(anchor="w", pady=(0, 15))

tk.Label(
    frame_results,
    text="Kaggle Model (Formal/Wikipedia Context):",
    font=("Helvetica", 10, "bold"),
).pack(anchor="w")
lbl_kaggle_result = tk.Label(frame_results, text="--", font=("Helvetica", 12))
lbl_kaggle_result.pack(anchor="w", pady=(0, 5))

root.mainloop()
