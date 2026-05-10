📌 Project Overview

This project is a Machine Learning and Natural Language Processing (NLP) based system that detects cyberbullying or toxic comments on social media platforms. The model analyzes user-generated text and classifies whether the content is abusive, harmful, or non-toxic.

Cyberbullying has become a major issue across online platforms, and this project aims to automate the detection process using supervised machine learning techniques.

🚀 Features
Text preprocessing and cleaning
Stopword removal
TF-IDF vectorization
Toxic comment classification
Machine Learning model training
Accuracy and performance evaluation
Predict custom user input
🛠️ Technologies Used
Python
Pandas
NumPy
Scikit-learn
NLTK
Joblib
📂 Dataset

The project uses a toxic comment dataset containing social media comments labeled as toxic or non-toxic.

Suggested datasets:

Jigsaw Toxic Comment Dataset
Twitter Hate Speech Dataset
Cyberbullying Classification Dataset
📊 Machine Learning Models

The following algorithms can be used:

Naive Bayes
Logistic Regression
Support Vector Machine (SVM)
Random Forest

Current implementation uses:

Multinomial Naive Bayes
⚙️ Installation
1️⃣ Clone the Repository
git clone https://github.com/your-username/Cyberbullying-Detection.git
cd Cyberbullying-Detection
2️⃣ Install Dependencies
pip install -r requirements.txt
3️⃣ Download NLTK Stopwords
import nltk
nltk.download('stopwords')
▶️ Run the Project

Run the training script:

python train.py

Run prediction script:

python predict.py
🧹 Text Preprocessing

The preprocessing pipeline includes:

Lowercasing text
Removing special characters
Removing stopwords
Tokenization
Text vectorization using TF-IDF
📈 Model Evaluation

Evaluation metrics used:

Accuracy Score
Precision
Recall
F1-Score
Classification Report
📌 Example Prediction
Input
You are stupid and useless
Output
Toxic Comment Detected
📁 Project Structure
Cyberbullying-Detection/
│
├── dataset/
│   └── train.csv
│
├── models/
│   └── model.pkl
│
├── train.py
├── predict.py
├── requirements.txt
├── README.md
└── app.py
🌐 Future Improvements
Deep Learning implementation
BERT/Transformer models
Real-time social media monitoring
Web application deployment
Multi-language support
🤝 Contributing

Contributions are Sakshi, Yash Raj Mani, Arghya Arpita


📜 License

This project is licensed under the MIT License.
