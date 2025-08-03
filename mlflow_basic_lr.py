import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import pandas as pd

# Generate sample data
X, y = make_regression(n_samples=1000, n_features=3, noise=0.1, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Set MLflow tracking
mlflow.set_experiment("Linear_Regression_Example")

# Start MLflow run
with mlflow.start_run(run_name="simple_linear_model"):
    # Train model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    
    # Log parameters
    mlflow.log_param("model_type", "LinearRegression")
    
    # Log metrics
    mlflow.log_metric("mse", mse)
    
    # Log model
    mlflow.sklearn.log_model(model, "model")
    
    # Log a sample dataset as an artifact
    pd.DataFrame(X_train, columns=['feature1', 'feature2', 'feature3']).to_csv('train_data.csv', index=False)
    mlflow.log_artifact('train_data.csv')
    
    print(f"Model trained with MSE: {mse:.4f}")
    print(f"Run ID: {mlflow.active_run().info.run_id}")
    print("MLflow UI can be accessed at http://localhost:5000 after starting the server")

# To view results programmatically without the UI
runs = mlflow.search_runs(experiment_ids=[mlflow.get_experiment_by_name("Linear_Regression_Example").experiment_id])
print("\nExperiment Runs:")
print(runs[['run_id', 'metrics.mse', 'params.model_type']])