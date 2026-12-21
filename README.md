# HealthWise · CHD Fuzzy Expert System

Explore how six fuzzy rules turn blood pressure, cholesterol and heart rate into two coronary heart disease (CHD) model scores. Compare Mamdani and Sugeno outputs, inspect the membership curve and trace each result to its active rules.

**Educational use only.** The scores range from 0 to 4. They are neither probabilities nor medical diagnoses. Use simulated inputs.

![Case 03 with three active rules and both model scores](docs/base.png)

## Run the dashboard

Use Python 3.11 or 3.12. From the repository root, run these commands in Windows PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe dashboard.py
```

On macOS or Linux, create the environment with `python3 -m venv .venv` and use `.venv/bin/python` for the two remaining commands.

Open [localhost on port 5050](http://127.0.0.1:5050). Select a sample case to run it immediately, or adjust the inputs and press **Run inference**. The results header shows the last submitted values in BP / cholesterol / HR order.

## Try a comparison

Select **Case 02** with the base rules. Switch to **Hedge-modified rules** and run again with the same inputs. The hedge operators intensify Healthy (μ²) and soften Sick (√μ).

| Case 02 · 120 / 195 / 65 | Base | Hedge-modified |
| --- | ---: | ---: |
| Mamdani centroid | 0.728343 | 0.668778 |
| Sugeno weighted average | 0.750000 | 0.550000 |

![Case 02 using hedge-modified rules](docs/hedged.png)

The shaded area shows aggregated Mamdani membership. The teal line marks its centroid and the purple line marks the Sugeno score. The table ranks active rules by firing strength. If no rule fires, the dashboard displays a dash for each score.

## Reproduce the analysis

[dashboard.py](dashboard.py) calls the original [HealthWise.py](HealthWise.py) inference engine. The dashboard rounds scores to three decimals for display. See the [reference CSV](Outputs/all_patients_summary.csv) for six-decimal values.

Run `python HealthWise.py` in the configured environment to generate CSV tables, membership plots, sensitivity analysis, surface plots and a text summary in `chd_project_outputs/`. The [original examples](Outputs/) remain available separately.

## Author

Fawaz Mohammed Alwahidi
