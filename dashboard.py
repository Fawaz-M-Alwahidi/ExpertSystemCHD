from flask import Flask, render_template, request, abort
from HealthWise import CHDFuzzyExpertSystem

app = Flask(__name__)
model = CHDFuzzyExpertSystem()
fields = [
    ("bp", "Blood pressure", "mmHg", 100, 200),
    ("chol", "Cholesterol", "mg/dL", 100, 280),
    ("hr", "Heart rate", "bpm", 50, 200),
]
examples = [(105, 160, 55), (120, 195, 65), (165, 186, 95)]


@app.route("/", methods=["GET", "POST"])
def dashboard():
    values = examples[2]
    if request.method == "POST":
        values = tuple(request.form.get(key, type=int) for key, *_ in fields)
        for value, (_, _, _, low, high) in zip(values, fields):
            if value is None or not low <= value <= high:
                abort(400, "Enter whole numbers inside the displayed ranges.")
    hedged = request.form.get("mode") == "hedged"
    result = model.infer(*values, hedged=hedged)
    active = sorted((r for r in result["rules"] if r["firing_strength"] > 0),
                    key=lambda r: -r["firing_strength"])
    # Sample the curve for display only. Scores use the full universe.
    points = " ".join(f"{i},{160-150*y:.3f}"
                      for i, y in enumerate(result["aggregated"][::5]))
    return render_template("index.html", fields=fields, examples=examples,
                           values=values, hedged=hedged, result=result,
                           active=active, points=points, label=model.linguistic_label)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050)
