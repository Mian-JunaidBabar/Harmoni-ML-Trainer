# Harmoni ML Trainer: Project Health Predictor

This repository contains the standalone Machine Learning pipeline used to train the "Project Health" AI agent for the Harmoni Collaboration Platform.

## The Objective

To predict if a software/business task is **"At Risk"** of missing its deadline (taking >14 days to resolve) based purely on its metadata and title.

## The Dataset

Trained on 200,000+ real-world enterprise tasks from the **Apache JIRA Issues Dataset**.

## The Architecture (Hybrid NLP + Traditional ML)

Because deploying an LLM for simple risk prediction is resource-inefficient, we built a highly optimized CPU-bound model:

1. **TF-IDF Vectorization (NLP):** Extracts the semantic complexity of the task's title (e.g., "Fix typo" vs "Migrate Database").
2. **Feature Engineering:** Maps Jira priorities to Harmoni's internal Prisma schema (`URGENT, HIGH, MEDIUM, LOW`), identifies if the task is a Bug/Feature, and extracts the Day of the Week.
3. **Random Forest Classifier:** An ensemble of 100 decision trees that evaluates the combined numeric and text matrices to output a definitive Risk Probability.

## Results & "YES/NO" Meaning

- **YES (At Risk):** The model predicts the task will take >14 days. It shares characteristics with historically delayed enterprise tasks.
- **NO (Healthy):** The task is predicted to be resolved swiftly.

The resulting `project_health_nlp_model.pkl` is deployed directly into Harmoni's FastAPI backend for sub-10-millisecond inference, saving GPU VRAM exclusively for deep learning audio transcription.
