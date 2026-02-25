import pickle
import os

# Get project root folder automatically
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model_path = os.path.join(BASE_DIR, "spam_model.pkl")
vectorizer_path = os.path.join(BASE_DIR, "vectorizer.pkl")

# Load model
model = pickle.load(open(model_path, "rb"))
vectorizer = pickle.load(open(vectorizer_path, "rb"))

print("=== Spam Email Detector ===")

while True:
    message = input("\nEnter message (or type exit): ")

    if message.lower() == "exit":
        break

    data = vectorizer.transform([message])
    prediction = model.predict(data)

    if prediction[0] == 1:
        print("🚫 SPAM MESSAGE")
    else:
        print("✅ NOT SPAM")