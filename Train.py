import pickle
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import joblib

# Load the dataset
with open('data.pickle', 'rb') as f:
    dataset = pickle.load(f)

dataa = np.array(dataset['dataa'])  # Hand landmark features
labelsa = np.array(dataset['labelsa'])  # Corresponding gesture labels

# Convert labels to numerical values (encoding)
from sklearn.preprocessing import LabelEncoder
label_encoder = LabelEncoder()
labelsa = label_encoder.fit_transform(labelsa)  # Encode labels as numbers

# Normalize the data
scaler = StandardScaler()
dataa = scaler.fit_transform(dataa)

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(dataa, labelsa, test_size=0.4, random_state=42)

# Train an SVM model
model = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True)
model.fit(X_train, y_train)

# Evaluate the model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Save the trained model and scaler
joblib.dump(model, 'svm_sign_language_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(label_encoder, 'label_encoder.pkl')

print("Model training complete and saved successfully!")
