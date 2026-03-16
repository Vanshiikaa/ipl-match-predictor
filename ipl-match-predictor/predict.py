
import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle
import tkinter as tk
from tkinter import ttk

# ===== LOAD DATA =====
df = pd.read_csv('matches.csv')
df = df[['team1', 'team2', 'venue', 'toss_winner', 'toss_decision', 'winner']].dropna()

current_teams = [
    'Mumbai Indians',
    'Chennai Super Kings',
    'Royal Challengers Bangalore',
    'Kolkata Knight Riders',
    'Sunrisers Hyderabad',
    'Delhi Capitals',
    'Kings XI Punjab',
    'Rajasthan Royals'
]

df = df[df['team1'].isin(current_teams) &
        df['team2'].isin(current_teams) &
        df['winner'].isin(current_teams)]

# ===== ENCODE =====
le_dict = {}
for col in df.columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

X = df.drop('winner', axis=1)
y = df['winner']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ===== COMPARE SVM vs RANDOM FOREST =====
print("=" * 45)
print("       MODEL COMPARISON")
print("=" * 45)

# SVM kernels
best_svm_acc = 0
best_svm_kernel = 'linear'
print("\n--- SVM Kernels ---")
for kernel in ['linear', 'rbf', 'poly']:
    model = SVC(kernel=kernel)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test)) * 100
    print(f"SVM ({kernel:8s}) | Accuracy: {acc:.2f}%")
    if acc > best_svm_acc:
        best_svm_acc = acc
        best_svm_kernel = kernel

# Random Forest
print("\n--- Random Forest ---")
best_rf_acc = 0
best_rf_trees = 100
for n in [50, 100, 200]:
    rf = RandomForestClassifier(n_estimators=n, random_state=42)
    rf.fit(X_train, y_train)
    acc = accuracy_score(y_test, rf.predict(X_test)) * 100
    print(f"RF  (trees={n:3d}) | Accuracy: {acc:.2f}%")
    if acc > best_rf_acc:
        best_rf_acc = acc
        best_rf_trees = n

print("\n" + "=" * 45)
print(f"Best SVM:    {best_svm_kernel} kernel  → {best_svm_acc:.2f}%")
print(f"Best RF:     {best_rf_trees} trees      → {best_rf_acc:.2f}%")

if best_rf_acc > best_svm_acc:
    print("\n🏆 Random Forest wins!")
    best_model = RandomForestClassifier(n_estimators=best_rf_trees, random_state=42)
    model_name = f"Random Forest ({best_rf_trees} trees)"
else:
    print("\n🏆 SVM wins!")
    best_model = SVC(kernel=best_svm_kernel)
    model_name = f"SVM ({best_svm_kernel})"

best_model.fit(X_train, y_train)
print(f"\nUsing: {model_name}")
print("=" * 45)

# ===== SAVE BEST MODEL =====
with open('ipl_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
with open('le_dict.pkl', 'wb') as f:
    pickle.dump(le_dict, f)
print("Model saved! ✅")

# ===== GUI =====
def predict_winner():
    try:
        with open('ipl_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('le_dict.pkl', 'rb') as f:
            le_dict = pickle.load(f)

        input_data = pd.DataFrame({
            'team1':         [le_dict['team1'].transform([team1_var.get()])[0]],
            'team2':         [le_dict['team2'].transform([team2_var.get()])[0]],
            'venue':         [le_dict['venue'].transform([venue_var.get()])[0]],
            'toss_winner':   [le_dict['toss_winner'].transform([toss_var.get()])[0]],
            'toss_decision': [le_dict['toss_decision'].transform([decision_var.get()])[0]]
        })

        prediction = model.predict(input_data)
        winner = le_dict['winner'].inverse_transform(prediction)[0]
        result_label.config(text=f"🏆 Predicted Winner: {winner}", fg="#00ff99")
    except Exception as e:
        result_label.config(text=f"Error: {str(e)}", fg="red")

venues = sorted(le_dict['venue'].classes_.tolist())

root = tk.Tk()
root.title("IPL Match Predictor")
root.geometry("440x460")
root.configure(bg="#1a1a2e")

tk.Label(root, text="🏏 IPL Match Predictor", font=("Arial", 16, "bold"),
         bg="#1a1a2e", fg="#e94560").pack(pady=10)

frame = tk.Frame(root, bg="#1a1a2e")
frame.pack(padx=20, pady=5)

def row(label, var, options):
    tk.Label(frame, text=label, bg="#1a1a2e", fg="white", anchor='w').pack(fill='x')
    ttk.Combobox(frame, textvariable=var, values=options, width=38).pack(pady=3)

team1_var    = tk.StringVar(value=current_teams[0])
team2_var    = tk.StringVar(value=current_teams[1])
venue_var    = tk.StringVar(value=venues[0])
toss_var     = tk.StringVar(value=current_teams[0])
decision_var = tk.StringVar(value='bat')

row("Team 1:", team1_var, current_teams)
row("Team 2:", team2_var, current_teams)
row("Venue:", venue_var, venues)
row("Toss Winner:", toss_var, current_teams)
row("Toss Decision:", decision_var, ['bat', 'field'])

tk.Button(root, text="Predict Winner 🏏", command=predict_winner,
          bg="#e94560", fg="white", font=("Arial", 12, "bold"),
          padx=10, pady=5).pack(pady=12)

result_label = tk.Label(root, text="", font=("Arial", 13, "bold"),
                        bg="#1a1a2e", fg="#00ff99")
result_label.pack(pady=5)

root.mainloop()