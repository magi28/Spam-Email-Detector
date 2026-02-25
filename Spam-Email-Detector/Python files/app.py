import tkinter as tk
import pickle

# Load model
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Function to check message
def check_spam():
    message = text_input.get("1.0", tk.END).strip()

    if message == "":
        result_label.config(text="Please enter a message")
        return

    data = vectorizer.transform([message])
    prediction = model.predict(data)

    if prediction[0] == 1:
        result_label.config(text="🚫 SPAM MESSAGE", fg="red")
    else:
        result_label.config(text="✅ NOT SPAM", fg="green")

# Create window
root = tk.Tk()
root.title("Spam Email Detector")
root.geometry("400x300")

title = tk.Label(root, text="Spam Email Detector", font=("Arial", 16))
title.pack(pady=10)

text_input = tk.Text(root, height=6, width=40)
text_input.pack()

check_button = tk.Button(root, text="Check Message", command=check_spam)
check_button.pack(pady=10)

result_label = tk.Label(root, text="", font=("Arial", 14))
result_label.pack()

root.mainloop()