import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
import joblib
import time

print("[1/5] Loading issues.csv...")
start_time = time.time()

# Load only the columns we need to save RAM
cols_to_use = ['created', 'resolutiondate', 'priority', 'issuetype']
df = pd.read_csv('data/issues.csv', usecols=cols_to_use, nrows=300000)

print(f"Loaded {len(df)} rows. RAM used: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

print("[2/5] Engineering Features for Harmoni Prisma Schema...")
# Drop unresolved or broken date rows
df = df.dropna(subset=['resolutiondate', 'created', 'priority', 'issuetype'])

df['created'] = pd.to_datetime(df['created'], errors='coerce', utc=True)
df['resolutiondate'] = pd.to_datetime(df['resolutiondate'], errors='coerce', utc=True)
df = df.dropna(subset=['created', 'resolutiondate'])

# Target Variable: Did it take more than 14 days?
df['days_to_resolve'] = (df['resolutiondate'] - df['created']).dt.total_seconds() / 86400
df = df[df['days_to_resolve'] > 0]
df['is_at_risk'] = (df['days_to_resolve'] > 14).astype(int)

# --- MAP 1: PRISMA TASK PRIORITIES ---
# Mapping Jira to Harmoni (URGENT=4, HIGH=3, MEDIUM=2, LOW=1)
harmoni_priority_map = {
    'Blocker': 4, 'Critical': 4, 
    'Major': 3, 
    'Minor': 2, 
    'Trivial': 1
}
df['priority_weight'] = df['priority'].map(harmoni_priority_map).fillna(2) # Default MEDIUM

# --- MAP 2: PRISMA TAGS ---
# Simulate Harmoni tags based on Jira Issue Types
df['is_bug'] = df['issuetype'].apply(lambda x: 1 if 'Bug' in str(x) else 0)
df['is_feature'] = df['issuetype'].apply(lambda x: 1 if 'Feature' in str(x) else 0)

print("[3/5] Preparing training data...")
# Our clean, Prisma-aligned features: Priority Weight, Is Bug?, Is Feature?
X = df[['priority_weight', 'is_bug', 'is_feature']]
y = df['is_at_risk']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"[4/5] Training Predictive Random Forest on {len(X_train)} records...")
# n_jobs=-1 forces it to use all 12 threads of your i7-9850H!
clf = RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=-1, random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print("\n--- Harmoni Predictive Model Performance ---")
print(f"Accuracy:  {accuracy_score(y_test, y_pred) * 100:.2f}%")
print(f"Precision: {precision_score(y_test, y_pred) * 100:.2f}%")
print(f"Recall:    {recall_score(y_test, y_pred) * 100:.2f}%")
print("--------------------------------------------\n")

print("[5/5] Saving compiled model...")
joblib.dump({'model': clf}, 'models/project_health_model.pkl')

print(f"✅ Success! Training completed in {time.time() - start_time:.2f} seconds.")

# --- SANITY TEST ---
print("\n[TEST] Simulating Harmoni User Action:")
print("User creates an URGENT task and tags it as a 'bug'...")
# priority=4 (URGENT), is_bug=1, is_feature=0
test_X = pd.DataFrame({'priority_weight': [4], 'is_bug': [1], 'is_feature': [0]})
prediction = clf.predict(test_X)[0]
probability = clf.predict_proba(test_X)[0][1]

print(f"AI Prediction: Is At Risk? {'YES ⚠️' if prediction == 1 else 'NO ✅'} (Risk Probability: {probability*100:.1f}%)")