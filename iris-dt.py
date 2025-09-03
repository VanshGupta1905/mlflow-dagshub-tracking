import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load iris dataset



import dagshub
dagshub.init(repo_owner='VanshGupta1905', repo_name='mlflow-dagshub-tracking', mlflow=True)


# MLflow experiment tracking
mlflow.set_tracking_uri("https://dagshub.com/VanshGupta1905/mlflow-dagshub-tracking.mlflow")
mlflow.set_experiment("iris-classification-demo")
iris = datasets.load_iris()
X = iris.data
y = iris.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
with mlflow.start_run():
    # Parameters
    n_estimators = 70
    max_depth = 5

    # Train model
    clf = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    clf.fit(X_train, y_train)

    # Predictions
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    # Log params and metrics
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_metric("accuracy", acc)

    # Log model
    signature = infer_signature(X_train, clf.predict(X_train))

    mlflow.sklearn.log_model(
        sk_model=clf,
        name="model",
        signature=signature,
        input_example=X_train[:1],
        registered_model_name="iris-classification-demo"
    )

    print(f"Model logged with accuracy: {acc:.4f}")
