import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# 1. Load your hand data
data = pd.read_csv('hand_data.csv', header=None)
X = data.iloc[:, 1:] 
y = data.iloc[:, 0]

# 2. Train the AI
print("Training the brain... please wait.")
model = RandomForestClassifier(n_estimators=100)
model.fit(X, y)

# 3. Save it correctly as a BINARY file
with open('asl_model.pkl', 'wb') as f:
    # Protocol 4 is the most stable for modern Python
    pickle.dump(model, f, protocol=4)

print("SUCCESS! Real binary 'asl_model.pkl' created.")
