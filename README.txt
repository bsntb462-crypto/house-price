How to run this on your computer
=================================

1) Open a terminal inside this project folder and install the required
   packages:

   pip install -r requirements.txt

2) Start the server:

   python app.py

3) Open your browser at:

   http://127.0.0.1:5000

The site will now run live, connected to the trained model.

Notes
-----
- The model was trained from scratch on boston.csv using train_model.py
  (the price column is excluded from the inputs to avoid data leakage).
- To retrain: run `python train_model.py` — it will refresh model.pkl
  and meta.json automatically.
- Prices follow the historical Boston housing dataset scale (in
  thousands of dollars), not current market prices — this is called
  out in the site's design so it reads as an estimate, not a bug.
- Current model accuracy: R² ≈ 91% (Gradient Boosting), a strong result
  for this kind of dataset.

Project structure
------------------
app.py                -> the server (Flask)
train_model.py         -> model training code
boston.csv              -> the dataset
model.pkl / meta.json    -> the trained model and its metadata
templates/index.html      -> the full site design
