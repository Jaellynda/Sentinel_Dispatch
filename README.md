# Sentinel Dispatch: explainable emergency turnout prediction

![tests](https://github.com/Jaellynda/Sentinel_Dispatch/actions/workflows/tests.yml/badge.svg)

**Live app:** https://sentinel-dispatch.streamlit.app/

<img width="3018" height="1596" alt="Sentinel Dispatch dashboard" src="https://github.com/user-attachments/assets/b216561b-7a0b-4d34-ab24-817376f765b9" />

Sentinel Dispatch predicts **turnout time**, the seconds between a fire or EMS unit being dispatched and that unit starting to move, and explains each prediction so a dispatcher can see *why* the model expects a delay. An optional LLM layer turns the numbers into a short plain-language advisory.

## Why

Every second of turnout adds to total response time, and dispatchers can't act on a black-box number. This project pairs a predictive model with **SHAP explanations** for every individual prediction, so the output reads like "storm +30 s, rush hour +20 s" rather than just "95 s". The goal is decision support that people can question and trust.

## What's in the repo

| File | What it does |
|---|---|
| [`data_generator.py`](data_generator.py) | Generates the synthetic dataset of 5,000 incidents with known, documented effects (priority, weather, rush hour, unit type) |
| [`sentinel_dispatch_data.csv`](sentinel_dispatch_data.csv) | The generated dataset |
| [`Sentinel_Dispatch.ipynb`](Sentinel_Dispatch.ipynb) | Research notebook: feature engineering, a Keras DNN, a spatial generator with Haversine distances and road closures, a Folium heatmap, SHAP DeepExplainer, and LangChain agent experiments |
| [`model.py`](model.py) | Production model for the app: gradient-boosted trees with exact SHAP (TreeExplainer) |
| [`app.py`](app.py) | Streamlit dashboard: incident inputs, station map, prediction, per-feature explanation, SHAP force plot, optional Groq advisory |
| [`tests/`](tests) | Checks the model beats a baseline, learned the expected weather effect, and that SHAP values add up exactly to the prediction |

## Data

The data is **synthetic** and says so. Real dispatch records contain sensitive incident details, and many agencies, especially in regions that still rely on paper records, don't keep digital turnout logs at all. A generator with known rules lets me check that the model recovers the effects that were built in:

- Base turnout ~60 s ± 10 s noise
- Priority 1: −15 s · Priority 3: +20 s
- Storm or snow: +20–45 s
- Rush hour (07–09, 16–18): +15–30 s
- Engine or ladder (more gear to don): +10 s

The four station locations are real Seattle Fire Department stations (10, 18, 22, 28).

## Modelling

**Features:** incident type, unit type, priority, weather (one-hot), and hour of day encoded as sin/cos so 23:00 and 00:00 are neighbours.

| Model | Where | Test MAE |
|---|---|---|
| Predict the mean (baseline) | `model.py` | 17.1 s |
| 4-layer dense network (Keras) | notebook | 9.07 s |
| Gradient-boosted trees (scikit-learn) | `model.py` / app | 8.5 s |

Both models land near the noise floor the generator injects, so they recover nearly all of the signal that exists in the data. The app uses the tree model because it trains in seconds at startup and gets **exact** Shapley values from TreeExplainer. The tests check that `expected value + Σ SHAP = prediction`.

<img width="584" height="382" alt="DNN learning curve" src="https://github.com/user-attachments/assets/be215eef-9855-42c1-acb4-78ae93d7b2e7" />

## LLM advisory (optional)

With a `GROQ_API_KEY`, the app sends the prediction, the top three SHAP drivers, and the nearest-station distance to Llama 3.1 8B (on Groq) and asks for three bullet points. The prompt passes only computed numbers and tells the model not to add facts, so the advisory restates the model's output in words rather than inventing its own analysis. The dashboard works fully without a key.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py            # optional: export GROQ_API_KEY=...
python model.py                 # prints test MAE and an example prediction
pytest -q
```

## Limitations

- Synthetic data: the model learns the generator's rules, not real-world behaviour. The next step is validating on a public dataset such as Seattle's Real-Time Fire 911 Calls combined with published turnout standards (NFPA 1710).
- Turnout time doesn't depend on travel distance, so the map's nearest-station distance is context only. Travel time is a separate model.
- An LLM advisory is a convenience, not a decision. It should never override dispatcher judgement.

## Roadmap

- Train on real, open dispatch data and compare against the synthetic baseline
- Model travel time separately and add it to turnout for a total response estimate
- FastAPI endpoint for integration with CAD systems
- Study and research ERS (if any( in Uganda and Africa at large

## Tech stack

Python · pandas · scikit-learn · TensorFlow/Keras · SHAP · Folium · Streamlit · LangChain · Groq (Llama 3.1)
