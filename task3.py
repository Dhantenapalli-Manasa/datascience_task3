import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ----------------------------
# Step 1: Load the dataset
# ----------------------------
df = pd.read_csv("bank_data.csv")

print("Dataset shape:", df.shape)
print(df.head())
print(df.info())

# ----------------------------
# Step 2: Basic Data Cleaning
# ----------------------------

# Convert categorical columns using one-hot encoding
categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
categorical_cols.remove("y")  # 'y' is the target column
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# Map target column to binary: yes=1, no=0
df["y"] = df["y"].map({"yes":1, "no":0})

# ----------------------------
# Step 3: Split data into train/test
# ----------------------------
X = df.drop("y", axis=1)
y = df["y"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)
print("\nTraining set shape:", X_train.shape)
print("Test set shape:", X_test.shape)
# ----------------------------
# Step 4: Train Decision Tree Classifier
# ----------------------------
clf = DecisionTreeClassifier(random_state=42, max_depth=4)
clf.fit(X_train, y_train)

# ----------------------------
# Step 5: Make predictions
# ----------------------------
y_pred = clf.predict(X_test)

# ----------------------------
# Step 6: Evaluate model
# ----------------------------
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ----------------------------
# Step 7: Visualize the tree
# ----------------------------
plt.figure(figsize=(20,10))
plot_tree(clf, feature_names=X.columns, class_names=["No","Yes"], filled=True)
plt.savefig("decision_tree.png", dpi=100, bbox_inches='tight')
print("Decision tree visualization saved as 'decision_tree.png'")