# Harmoni ML Trainer

This repository contains the Machine Learning training pipeline for the Harmoni AI Collaboration platform.

It trains a Random Forest Classifier on the Apache JIRA Issues dataset to predict if a project/task is "At Risk" of missing deadlines based on historical resolution times, priority weights, and issue types.

## Setup

1. Place `issues.csv` in the `data/` folder.
2. Run `pip install -r requirements.txt`.
3. Run `python src/train.py`.
4. Copy the generated `.pkl` file from the `models/` directory into the main Harmoni FastAPI `app/models/` folder.