.PHONY: help setup data train test app clean

PY ?= python

help:
	@echo "make setup   install dependencies"
	@echo "make data    simulate / load the dataset only"
	@echo "make train   run the full training job"
	@echo "make test    run the test suite"
	@echo "make app     start the Streamlit demo"
	@echo "make clean   remove generated data, model and reports"

setup:
	$(PY) -m pip install -r requirements.txt

data:
	$(PY) -c "from src.data import load_dataframe; df = load_dataframe(); print(df.shape)"

train:
	$(PY) -m src.train

test:
	$(PY) -m pytest -q

app:
	$(PY) -m streamlit run app/streamlit_app.py

clean:
	rm -rf artifacts/*.joblib reports/figures/*.png reports/*.json reports/*.csv data/raw/*.csv
