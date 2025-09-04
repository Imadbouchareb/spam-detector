.PHONY: train test api app dvc-repro

train:
	python train.py

test:
	pytest -q

api:
	uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

app:
	streamlit run app/streamlit_app.py

dvc-repro:
	dvc repro || python train.py
