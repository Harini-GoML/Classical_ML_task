import mlflow
import mlflow.sklearn

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 1. Load Iris Dataset
iris = load_iris()

X = iris.data
y = iris.target

print("Dataset loaded successfully.")
print("Number of samples:", X.shape[0])
print("Number of features:", X.shape[1])

# 2. Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# 3. Create MLflow Experiment

mlflow.set_experiment("Iris_RandomForest_Experiments")

# FUNCTION TO RUN AN EXPERIMENT

def run_experiment(run_name, n_estimators, max_depth, min_samples_split):

    with mlflow.start_run(run_name=run_name):
        # Create model
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42
        )

        # Train model
        model.fit(X_train, y_train)

        # Make predictions
        y_pred = model.predict(X_test)

        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(
            y_test,
            y_pred,
            average="weighted"
        )

        recall = recall_score(
            y_test,
            y_pred,
            average="weighted"
        )

        f1 = f1_score(
            y_test,
            y_pred,
            average="weighted"
        )

        # Log hyperparameters
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("min_samples_split", min_samples_split)

        # Log metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)

        # Log trained model
        mlflow.sklearn.log_model(
            model,
            "random_forest_model"
        )

        # Print results
        print(run_name)
        print("\n")

        print("n_estimators:", n_estimators)
        print("max_depth:", max_depth)
        print("min_samples_split:", min_samples_split)

        print("Accuracy:", accuracy)
        print("Precision:", precision)
        print("Recall:", recall)
        print("F1 Score:", f1)


# Experiment 1
run_experiment(
    run_name="Experiment_1",
    n_estimators=50,
    max_depth=3,
    min_samples_split=2
)

# Experiment 2
run_experiment(
    run_name="Experiment_2",
    n_estimators=100,
    max_depth=5,
    min_samples_split=2
)

# Experiment 3
run_experiment(
    run_name="Experiment_3",
    n_estimators=200,
    max_depth=10,
    min_samples_split=5
)


print("\nAll 3 MLflow experiments completed!")
