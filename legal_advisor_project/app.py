from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model, vectorizer = pickle.load(open("legal_model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    user_input = request.form["problem"]

    input_vec = vectorizer.transform([user_input])

    prediction = model.predict(input_vec)

    return render_template("result.html", advice=prediction[0])

if __name__ == "__main__":
    app.run(debug=True)
