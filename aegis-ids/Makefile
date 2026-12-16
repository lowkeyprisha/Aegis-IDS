.PHONY: install test train run report ui eval demo
install:
	pip install -r requirements.txt
test:
	python -m pytest -q
train:
	python -m scripts.train
run:
	python -m scripts.run_pipeline --n 1600
report:
	python -m scripts.run_reporter
ui:
	streamlit run ui/app.py
eval:
	python -m evaluation.evaluate
demo:
	python -m scripts.demo
