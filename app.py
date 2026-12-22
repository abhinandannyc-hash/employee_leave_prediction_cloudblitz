import os
import joblib
import numpy as np
from flask import Flask, render_template_string, request

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "ml_knn.pkl"))


def years(a, b):
    return [(str(y), y) for y in range(a, b + 1)]


# (name, label, choices) in the same order as the model's training columns
FIELDS = [
    ("education", "Education", [("Bachelors", 0), ("Masters", 1), ("PhD", 2)]),
    ("joining", "Joining year", years(2012, 2018)),
    ("city", "City", [("Bangalore", 0), ("New Delhi", 1), ("Pune", 2)]),
    ("tier", "Payment tier", years(1, 3)),
    ("age", "Age", years(22, 41)),
    ("gender", "Gender", [("Female", 0), ("Male", 1)]),
    ("benched", "Ever benched", [("No", 0), ("Yes", 1)]),
    ("experience", "Experience in current domain (years)", years(0, 7)),
]


def fit_scaler():
    """Recover the StandardScaler mean and std from the scaled training data."""
    means, stds = [], []
    for i, (_, _, choices) in enumerate(FIELDS):
        levels = np.unique(model._fit_X[:, i].round(8))
        low, high = choices[0][1], choices[-1][1]
        std = (high - low) / (levels[-1] - levels[0])
        means.append(low - levels[0] * std)
        stds.append(std)
    return np.array(means), np.array(stds)


MEAN, STD = fit_scaler()

PAGE = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Employee Leave Prediction</title>
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700&display=swap" rel="stylesheet">
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:Poppins,system-ui,sans-serif;min-height:100vh;padding:32px 16px;color:#2a1650;
 background:linear-gradient(135deg,#6d28d9,#db2777 55%,#f59e0b) fixed}
main{max-width:760px;margin:auto;background:#fff;border-radius:24px;overflow:hidden}
header{padding:32px;text-align:center;color:#fff;background:linear-gradient(90deg,#4338ca,#7c3aed,#be185d)}
h1{font-size:1.9rem}
form{padding:28px;display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px}
.field{padding:14px;border-radius:14px;border-left:6px solid}
.field:nth-child(4n+1){background:#ede9fe;border-color:#7c3aed}
.field:nth-child(4n+2){background:#fce7f3;border-color:#db2777}
.field:nth-child(4n+3){background:#ccfbf1;border-color:#0d9488}
.field:nth-child(4n){background:#fef3c7;border-color:#d97706}
label{display:block;font-weight:600;font-size:.9rem;margin-bottom:6px}
select{width:100%;padding:10px;font:inherit;color:inherit;background:#fff;border:1px solid #c4b5fd;border-radius:8px}
select:focus,button:focus-visible{outline:3px solid #2a1650}
button{grid-column:1/-1;padding:15px;border:0;border-radius:12px;cursor:pointer;color:#fff;
 font:700 1.05rem Poppins,system-ui,sans-serif;background:linear-gradient(90deg,#7c3aed,#db2777)}
button:hover{filter:brightness(1.1)}
.result{margin:0 28px 28px;padding:20px;border-radius:14px;color:#fff;text-align:center}
.leave{background:#be123c}.stay{background:#047857}
.result strong{display:block;font-size:1.5rem}
</style>
</head>
<body>
<main>
  <header>
    <h1>Employee Leave Prediction</h1>
    <p>Choose the employee details to see whether they are likely to leave.</p>
  </header>
  <form method="post" action="/#result">
    {% for name, label, choices in fields %}
    <div class="field">
      <label for="{{ name }}">{{ label }}</label>
      <select id="{{ name }}" name="{{ name }}" required>
        {% for text, value in choices %}
        <option value="{{ value }}" {% if values.get(name) == value|string %}selected{% endif %}>{{ text }}</option>
        {% endfor %}
      </select>
    </div>
    {% endfor %}
    <button type="submit">Predict</button>
  </form>
  {% if leave is not none %}
  <div id="result" class="result {{ 'leave' if leave else 'stay' }}">
    <strong>{{ "Likely to leave" if leave else "Likely to stay" }}</strong>
    {{ votes }} of {{ k }} similar employees left.
  </div>
  {% endif %}
</main>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def home():
    leave, votes = None, None
    if request.method == "POST":
        row = np.array([[float(request.form[name]) for name, _, _ in FIELDS]])
        scaled = (row - MEAN) / STD
        leave = bool(model.predict(scaled)[0] == 1)
        votes = round(model.predict_proba(scaled)[0][1] * model.n_neighbors)
    return render_template_string(
        PAGE, fields=FIELDS, values=request.form,
        leave=leave, votes=votes, k=model.n_neighbors,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
