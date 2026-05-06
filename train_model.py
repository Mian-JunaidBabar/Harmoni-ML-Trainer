import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
import joblib
import time

print("[1/5] Loading issues.csv (Harmoni Prisma-Compatible Mode)...")
start_time = time.time()

# We load 'summary' (which matches Harmoni's Task.title)
cols_to_use =['created', 'resolutiondate', 'priority', 'summary']

# Load 250,000 rows
df = pd.read_csv('data/issues.csv', usecols=cols_to_use, nrows=250000)

print(f"Loaded {len(df)} rows. Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

print("[2/5] Cleaning & Engineering Features for Harmoni...")
df = df.dropna(subset=['resolutiondate', 'created', 'summary'])

# Convert dates
df['created'] = pd.to_datetime(df['created'], errors='coerce', utc=True)
df['resolutiondate'] = pd.to_datetime(df['resolutiondate'], errors='coerce', utc=True)
df = df.dropna(subset=['created', 'resolutiondate'])

# Target Variable: Did it take more than 14 days?
df['days_to_resolve'] = (df['resolutiondate'] - df['created']).dt.total_seconds() / (24 * 3600)
df = df[df['days_to_resolve'] > 0]
df['is_at_risk'] = (df['days_to_resolve'] > 14).astype(int)

# ==========================================
# TRANSLATING JIRA TO HARMONI PRISMA SCHEMA
# ==========================================
# Harmoni uses: URGENT(4), HIGH(3), MEDIUM(2), LOW(1)
harmoni_priority_map = {
    'Blocker': 4,  # -> URGENT
    'Critical': 4, # -> URGENT
    'Major': 3,    # -> HIGH
    'Minor': 2,    # -> MEDIUM
    'Trivial': 1   # -> LOW
}
df['priority_weight'] = df['priority'].map(harmoni_priority_map).fillna(2)

# Feature 2: Task Title Complexity (Length of the title)
df['title_length'] = df['summary'].astype(str).apply(len)

print("[3/5] Preparing training data...")
# Our model only needs these two features! No complex encoders needed.
X = df[['priority_weight', 'title_length']]
y = df['is_at_risk']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"[4/5] Training Random Forest on {len(X_train)} records...")
clf = RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print("\n--- Harmoni Model Performance ---")
print(f"Accuracy:  {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(f"Precision: {precision_score(y_test, y_pred) * 100:.2f}%")
print(f"Recall:    {recall_score(y_test, y_pred) * 100:.2f}%")
print("---------------------------------\n")

print("[5/5] Saving model...")
# We only need to save the model now!
joblib.dump({'model': clf}, 'project_health_model.pkl')

print(f"✅ Success! Training completed in {time.time() - start_time:.2f} seconds.")

# --- SANITY TEST ---
print("\n[TEST] Harmoni predicts an URGENT task with a massive 150-character title...")
test_X = pd.DataFrame({'priority_weight': [4], 'title_length': [150]})
prediction = clf.predict(test_X)[0]
probability = clf.predict_proba(test_X)[0][1]
print(f"Result: Is At Risk? {'YES' if prediction == 1 else 'NO'} (Confidence: {probability*100:.1f}%)")