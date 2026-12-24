import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

with open(Path(__file__).parent / "AdaBoost.pkl", "rb") as f:
    model = pickle.load(f)

# The pickle stores no encoders. These codes assume LabelEncoder (alphabetical order).
# Each entry is (text shown on screen, number sent to the model).
CHOICES = {
    "Sex": [("Female", 0), ("Male", 1)],
    "ChestPainType": [("Asymptomatic", 0), ("Atypical angina", 1), ("Non-anginal pain", 2), ("Typical angina", 3)],
    "FastingBS": [("120 mg/dl or lower", 0), ("Above 120 mg/dl", 1)],
    "RestingECG": [("LV hypertrophy", 0), ("Normal", 1), ("ST-T abnormality", 2)],
    "ExerciseAngina": [("No", 0), ("Yes", 1)],
    "ST_Slope": [("Down", 0), ("Flat", 1), ("Up", 2)],
}

# name: (min, max, step, example)
NUMBERS = {
    "Age": (18, 100, "1", "50"),
    "RestingBP": (60, 250, "1", "130"),
    "Cholesterol": (80, 700, "1", "220"),
    "MaxHR": (50, 220, "1", "140"),
    "Oldpeak": (-3, 7, "0.1", "1.0"),
}

LABELS = {
    "Age": "Age (years)",
    "Sex": "Sex",
    "ChestPainType": "Chest pain type",
    "RestingBP": "Resting blood pressure (mm Hg)",
    "Cholesterol": "Cholesterol (mg/dl)",
    "FastingBS": "Fasting blood sugar",
    "RestingECG": "Resting ECG",
    "MaxHR": "Maximum heart rate",
    "ExerciseAngina": "Chest pain during exercise",
    "Oldpeak": "Oldpeak (ST depression)",
    "ST_Slope": "ST slope",
}

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Heart Disease Predictor</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; color: #172b3a;
         background: linear-gradient(135deg, #0f766e, #1e3a8a); min-height: 100vh; padding: 32px 16px; }
  .card { max-width: 780px; margin: auto; background: #fff; border-radius: 20px; overflow: hidden;
          box-shadow: 0 24px 60px rgba(0,0,0,.3); }
  header { padding: 28px 32px; background: #f0fdfa; border-bottom: 1px solid #d5efe9; }
  h1 { font-size: 1.7rem; color: #0f766e; }
  header p { margin-top: 6px; color: #52677a; }
  form { padding: 28px 32px; display: grid; grid-template-columns: repeat(2, 1fr); gap: 18px; }
  label { display: block; font-size: .85rem; font-weight: 600; margin-bottom: 6px; }
  input, select { width: 100%; padding: 12px; font: inherit; border: 1px solid #cbd8e1;
                  border-radius: 10px; background: #fbfdff; }
  input:focus, select:focus { outline: 3px solid #99f6e4; border-color: #0f766e; }
  button { grid-column: 1 / -1; padding: 14px; font: inherit; font-weight: 700; color: #fff; border: 0;
           border-radius: 10px; cursor: pointer; background: linear-gradient(90deg, #0f766e, #1d4ed8); }
  button:hover { filter: brightness(1.1); }
  .result, .error { margin: 28px 32px 0; padding: 20px; border-radius: 14px; }
  .result h2 { margin-bottom: 6px; }
  .high { background: #fef2f2; border-left: 6px solid #dc2626; }
  .low { background: #ecfdf5; border-left: 6px solid #059669; }
  .error { background: #fef2f2; border-left: 6px solid #dc2626; }
  footer { padding: 0 32px 24px; font-size: .8rem; color: #6b7f90; text-align: center; }
  @media (max-width: 600px) { form { grid-template-columns: 1fr; } header, form { padding: 22px; } }
</style>
</head>
<body>
<main class="card">
  <header>
    <h1>&#10084;&#65039; Heart Disease Predictor</h1>
    <p>Enter the patient details to get the model's prediction.</p>
  </header>

  {% if error %}<div class="error">{{ error }}</div>{% endif %}

  {% if prediction is not none %}
  <div class="result {{ 'high' if prediction == 1 else 'low' }}">
    <h2>{{ "Heart disease likely" if prediction == 1 else "Heart disease unlikely" }}</h2>
    <p>This is the model's estimate, not a diagnosis. Please see a doctor about any symptoms.</p>
  </div>
  {% endif %}

  <form method="post">
    {% for name in features %}
    <div>
      <label for="{{ name }}">{{ labels[name] }}</label>
      {% if name in choices %}
      <select id="{{ name }}" name="{{ name }}" required>
        {% for text, code in choices[name] %}
        <option value="{{ code }}" {% if values.get(name) == code|string %}selected{% endif %}>{{ text }}</option>
        {% endfor %}
      </select>
      {% else %}
      {% set low, high, step, example = numbers[name] %}
      <input id="{{ name }}" name="{{ name }}" type="number" min="{{ low }}" max="{{ high }}"
             step="{{ step }}" value="{{ values.get(name, example) }}" required>
      {% endif %}
    </div>
    {% endfor %}
    <button type="submit">Predict Result</button>
  </form>
  <footer>For learning and demonstration only. This is not medical advice.</footer>
</main>
</body>
</html>
"""


def encode(form):
    """Turn the submitted form into one row in the model's column order."""
    row = {}
    for name in model.feature_names_in_:
        if name in CHOICES:
            code = int(form[name])
            if code not in [c for _, c in CHOICES[name]]:
                raise ValueError(name)
            row[name] = code
        else:
            low, high = NUMBERS[name][:2]
            value = float(form[name])
            if not low <= value <= high:
                raise ValueError(name)
            row[name] = value
    return pd.DataFrame([row])


@app.route("/", methods=["GET", "POST"])
def home():
    prediction, error, status = None, None, 200
    if request.method == "POST":
        try:
            prediction = int(model.predict(encode(request.form))[0])
        except (KeyError, ValueError):
            error, status = "Please check that every field has a valid value.", 400
    page = render_template_string(
        PAGE, features=model.feature_names_in_, choices=CHOICES, numbers=NUMBERS,
        labels=LABELS, values=request.form, prediction=prediction, error=error,
    )
    return page, status


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
