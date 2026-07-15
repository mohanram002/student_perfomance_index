from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load saved model
model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    hours = float(request.form["hours_studied"])
    score = float(request.form["previous_score"])
    activity = int(request.form["extracurricular"])
    sleep = float(request.form["sleep_hours"])
    papers = float(request.form["question_papers"])

    prediction = model.predict([
        [hours, score, activity, sleep, papers]
    ])

    return render_template(
        "index.html",
        prediction=round(prediction[0], 2)
    )

if __name__ == "__main__":
    app.run(debug=True)