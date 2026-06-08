from zipfile import ZipFile
import os
from pathlib import Path
import pandas as pd
from sklearn.pipeline import Pipeline
from mlflow.models import infer_signature
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, roc_auc_score
import mlflow
from hyperopt import hp, fmin, tpe, Trials, STATUS_OK

# The downloaded dataset zip file is unzipped.
with ZipFile("archive.zip","r") as z:
    z.extractall(path="mlops_project/extracted")

# CSV file is loaded into a Pandas DataFrame.
creditcard = pd.read_csv("mlops_project/extracted/creditcard.csv")

# A directory for recording the results is created. If the directory exists, it will continue.
os.makedirs("outputs", exist_ok=True)
# txt files for each model are created to store the results.
Path("outputs/svm_output.txt").touch(exist_ok=True)
Path("outputs/decision_tree_output.txt").touch(exist_ok=True)
Path("outputs/random_forest_output.txt").touch(exist_ok=True)
# Clears the contents of three different text files under the outputs folder or recreates them as empty if they do not
# exist.
Path("outputs/svm_output.txt").write_text("")
Path("outputs/decision_tree_output.txt").write_text("")
Path("outputs/random_forest_output.txt").write_text("")
# The dataset is split into features (x) and target labels (y).
x = creditcard.drop(columns=["Class"])
y = creditcard["Class"]

# The dataset is first split into training and test sets using stratify=y to ensure the fraud ratio is identical in
# both train and test splits. Then, the training set is further split into training and validation sets, also using
# stratify=y_train.
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
x_train, x_val, y_train, y_val = train_test_split(x_train, y_train, test_size=0.2, random_state=42, stratify=y_train)

# MLflow tracking server URI and the experiment name are configured.
mlflow.set_tracking_uri(uri="http://127.0.0.1:8080")
mlflow.set_experiment("mlops_Project")


def svm_model():
    """
    This function creates a Support Vector Machine (SVM) classification pipeline using scikit-learn. The pipeline
    combines StandardScaler for feature scaling and LinearSVC for classification. Hyperopt is used to tune the
    regularization parameter C over 20 trials using TPE, which uses the past evaluations to make better parameter
    combinations in the next trial. class_weight = "balanced" is used for handling the imbalanced dataset by giving
    more penalties to mistakes on the minority (fraud) class more heavily than the majority (normal) class. The
    accuracy, recall, precision, F1 score, and ROC-AUC are calculated on the validation set and logged. ROC-AUC is
    computed from the decision scores produced by LinearSVC using decision_function. Each trial  is processed as a
    nested MLflow run. The results are appended to a text file and logged as an MLflow artifact.
    """
    def objective(params):
        svm = Pipeline([
            ("scaler", StandardScaler()),
            # A Pipeline is used to combine feature scaling and classification into a single workflow. StandardScaler
            # is fitted only on the training data and then applied to validation data, preventing data leakage.
            ("model", LinearSVC(C=params["C"], class_weight="balanced", random_state=42, max_iter=5000))
        ])
        # LinearSVC model is trained with balanced class weights to handle imbalanced dataset. max_iter=5000 allows
        # the model up to 5000 iterations to converge.
        svm.fit(x_train, y_train)
        # The trained model makes predictions on the validation set.
        svm_pred = svm.predict(x_val)
        # Accuracy, recall, precision, and F1 score are computed from predicted labels. ROC-AUC is calculated using
        # decision scores returned by decision_function.
        svm_accuracy = accuracy_score(y_val, svm_pred)
        svm_recall = recall_score(y_val, svm_pred, zero_division=0)
        svm_precision = precision_score(y_val, svm_pred, zero_division=0)
        svm_f1 = f1_score(y_val, svm_pred, zero_division=0)
        y_score = svm.decision_function(x_val)
        svm_roc_auc = roc_auc_score(y_val, y_score)

        # A nested MLflow run starts for the SVM model.
        with mlflow.start_run(run_name="svm_model", nested=True):
            # All hyperparameters and evaluation metrics are logged to MLflow.
            mlflow.log_params(params)
            mlflow.log_metric("svm_accuracy", svm_accuracy)
            mlflow.log_metric("svm_recall", svm_recall)
            mlflow.log_metric("svm_precision", svm_precision)
            mlflow.log_metric("svm_f1", svm_f1)
            mlflow.log_metric("svm_roc_auc", svm_roc_auc)
            # A tag to the MLflow run describing the SVM model training information is added.
            mlflow.set_tag("SVM Training Info", "SVM model")
            # The model signature is inferred.
            signature_svm = infer_signature(x_train, svm.predict(x_train))
            # The model is logged.
            mlflow.sklearn.log_model(
                sk_model=svm,
                name="SVM_Model",
                signature=signature_svm,
                input_example=x_train[:5],
                registered_model_name="svm-tracking",
            )
            # The trial results are appended to output file and logged as MLflow artifact.
            with open("outputs/svm_output.txt", "a") as f:
                f.write(f"C = {params['C']}  Accuracy = {svm_accuracy}  Recall = {svm_recall}  Precision = {svm_precision}  F1 = {svm_f1}  ROC-AUC = {svm_roc_auc}\n")
            mlflow.log_artifact("outputs/svm_output.txt")
            # The evaluation metrics and loss are returned. Loss is calculated as 1-f1, since F1 balances precision and
            # recall.
        return {"svm_accuracy": svm_accuracy, "svm_recall":svm_recall, "svm_precision":svm_precision, "svm_f1":svm_f1, "svm_roc_auc":svm_roc_auc, "loss":1-svm_f1,  "status":STATUS_OK}

    # C controls the strength of regularization.
    search_space = {
        "C": hp.uniform("C", 0.1, 10)
    }

    # An MLflow run starts for SVM hyperparameter optimization.
    with mlflow.start_run(run_name="svm_model_hyperopt"):
        # Each trial is stored. fmin is run to search for the best C value based on the objective function.
        trials = Trials()
        best = fmin(
            fn=objective,
            space=search_space,
            algo=tpe.suggest,
            max_evals=20,
            trials=trials
        )
        # Best found hyperparameters are logged for traceability.
        mlflow.log_params({"best_" + name: v for name, v in best.items()})


def decision_tree_model():
    """
    This function creates a Decision Tree classifier using scikit-learn. Hyperopt is used to tune the max_depth
    hyperparameter over 20 trials using TPE. class_weight = "balanced" is used to handle the class imbalance in the
    fraud detection dataset. Accuracy, recall, precision, F1 score, and ROC-AUC are calculated on the validation set
    and logged. ROC-AUC is computed using the class probabilities returned by predict_proba. Each trial is processed
    as a nested MLflow run. The results are recorded into a file and logged as an MLflow artifact.
    """
    def objective(params):
        # Converted float to int since quniform returns floats.
        params["max_depth"] = int(params["max_depth"])
        decision_tree = DecisionTreeClassifier(class_weight="balanced", random_state=42, **params)
        # DecisionTreeClassifier is trained with balanced class weights to handle the imbalanced dataset.
        decision_tree.fit(x_train, y_train)
        # The trained model makes predictions on the validation set.
        decision_tree_pred = decision_tree.predict(x_val)
        # Accuracy, recall, precision, and F1 score are computed from predicted labels. ROC-AUC is calculated using the
        # positive class probabilities returned by predict_proba.
        decision_tree_accuracy = accuracy_score(y_val, decision_tree_pred)
        decision_tree_recall = recall_score(y_val, decision_tree_pred, zero_division=0)
        decision_tree_precision = precision_score(y_val, decision_tree_pred, zero_division=0)
        decision_tree_f1 = f1_score(y_val, decision_tree_pred, zero_division=0)
        decision_tree_roc_auc = roc_auc_score(y_val, decision_tree.predict_proba(x_val)[:,1])


        # A nested MLflow run starts for the Decision Tree model.
        with mlflow.start_run(run_name="decision_tree_model", nested=True):
            # All hyperparameters and evaluation metrics are logged to MLflow.
            mlflow.log_params(params)
            mlflow.log_metric("decision_tree_accuracy", decision_tree_accuracy)
            mlflow.log_metric("decision_tree_recall", decision_tree_recall)
            mlflow.log_metric("decision_tree_precision", decision_tree_precision)
            mlflow.log_metric("decision_tree_f1", decision_tree_f1)
            mlflow.log_metric("decision_tree_roc_auc", decision_tree_roc_auc)
            # A tag to the MLflow run describing the Decision Tree model training information is added.
            mlflow.set_tag("Decision Tree Training Info", "Decision Tree model")
            # The model signature is inferred.
            signature_decision_tree = infer_signature(x_train, decision_tree.predict(x_train))
            # The model is logged.
            mlflow.sklearn.log_model(
                sk_model=decision_tree,
                name="Decision_Tree_Model",
                signature=signature_decision_tree,
                input_example=x_train[:5],
                registered_model_name="dt-tracking",
            )
            # The trial results are appended to output file and logged as MLflow artifact.
            with open("outputs/decision_tree_output.txt", "a") as f:
                f.write(f"max_depth = {params['max_depth']}  Accuracy = {decision_tree_accuracy}  Recall = {decision_tree_recall}  Precision = {decision_tree_precision}  F1 = {decision_tree_f1}  ROC-AUC = {decision_tree_roc_auc}\n")
            mlflow.log_artifact("outputs/decision_tree_output.txt")

        # The evaluation metrics and loss are returned. Loss is calculated as 1-F1, since F1 balances precision and
        # recall.
        return {"decision_tree_accuracy": decision_tree_accuracy, "decision_tree_recall": decision_tree_recall, "decision_tree_precision": decision_tree_precision, "decision_tree_f1": decision_tree_f1, "decision_tree_roc_auc":decision_tree_roc_auc, "loss": 1-decision_tree_f1, "status":STATUS_OK}

    # max_depth controls the maximum depth of the tree, limiting its complexity.
    search_space = {
        "max_depth": hp.quniform("max_depth", 1, 7, 1)
    }

    # An MLflow run starts for Decision Tree hyperparameter optimization.
    with mlflow.start_run(run_name="decision_tree_model_hyperopt"):
        # Trials stores the results of all evaluations. fmin is run to search for the best max_depth value based on the
        # objective function.
        trials = Trials()
        best = fmin(
            fn=objective,
            space=search_space,
            algo=tpe.suggest,
            max_evals=20,
            trials=trials
        )
        # Best found hyperparameters are logged for traceability.
        mlflow.log_params({"best_" + name: v for name, v in best.items()})


def random_forest_model():
    """
    This function creates a Random Forest classifier using scikit-learn. Hyperopt is used to tune the n_estimators
    hyperparameter over 20 trials using TPE. class_weight = "balanced" is used for handling the imbalanced dataset.
    Accuracy, recall, precision, F1 score, and ROC-AUC are calculated on the validation set and logged. ROC-AUC is
    computed using the positive class probabilities returned by predict_proba. Each trial is processed as a  nested
    MLflow run. The results are recorded into a file and logged as an MLflow artifact.
    """
    def objective(params):
        # Converted float to int since quniform returns floats.
        params["n_estimators"] = int(params["n_estimators"])
        random_forest = RandomForestClassifier(class_weight="balanced",random_state=42, **params)
        # RandomForestClassifier is trained with balanced class weights to handle the imbalanced dataset.
        random_forest.fit(x_train, y_train)
        # The trained model makes predictions on the validation set.
        random_forest_pred = random_forest.predict(x_val)
        # Accuracy, recall, precision, and F1 score are computed from predicted labels. ROC-AUC is calculated using the
        # positive class probabilities returned by predict_proba.
        random_forest_accuracy = accuracy_score(y_val, random_forest_pred)
        random_forest_recall = recall_score(y_val, random_forest_pred, zero_division=0)
        random_forest_precision = precision_score(y_val, random_forest_pred, zero_division=0)
        random_forest_f1 = f1_score(y_val, random_forest_pred, zero_division=0)
        random_forest_roc_auc = roc_auc_score(y_val, random_forest.predict_proba(x_val)[:,1])

        # A nested MLflow run starts for the Random Forest model.
        with mlflow.start_run(run_name="random_forest_model", nested=True):
            # All hyperparameters and evaluation metrics are logged to MLflow.
            mlflow.log_params(params)
            mlflow.log_metric("random_forest_accuracy", random_forest_accuracy)
            mlflow.log_metric("random_forest_recall", random_forest_recall)
            mlflow.log_metric("random_forest_precision", random_forest_precision)
            mlflow.log_metric("random_forest_f1", random_forest_f1)
            mlflow.log_metric("random_forest_roc_auc", random_forest_roc_auc)
            # A tag to the MLflow run describing the Random Forest model training information is added.
            mlflow.set_tag("Random Forest Training Info", "Random Forest model")
            # The model signature is inferred.
            signature_random_forest = infer_signature(x_train, random_forest.predict(x_train))
            # The model is logged.
            mlflow.sklearn.log_model(
                sk_model=random_forest,
                name="Random_Forest_Model",
                signature=signature_random_forest,
                input_example=x_train[:5],
                registered_model_name="rf-tracking",
            )
            # The trial results are appended to output file and logged as MLflow artifact.
            with open("outputs/random_forest_output.txt", "a") as f:
                f.write(f"n_estimators={params['n_estimators']}  Accuracy = {random_forest_accuracy}  Recall = {random_forest_recall}  Precision = {random_forest_precision}  F1 = {random_forest_f1}  ROC-AUC = {random_forest_roc_auc}\n")
            mlflow.log_artifact("outputs/random_forest_output.txt")
            # The evaluation metrics and loss are returned. Loss is calculated as 1-f1, since F1 balances precision and
            # recall.
        return {"random_forest_accuracy": random_forest_accuracy, "random_forest_recall": random_forest_recall, "random_forest_precision": random_forest_precision, "random_forest_f1": random_forest_f1, "random_forest_roc_auc": random_forest_roc_auc, "loss": 1-random_forest_f1, "status":STATUS_OK}

    # n_estimators controls the number of trees in the Random Forest model.
    search_space = {
        "n_estimators": hp.quniform("n_estimators", 100, 500, 50)
    }
    # An MLflow run starts for Random Forest hyperparameter optimization.
    with mlflow.start_run(run_name="random_forest_model_hyperopt"):
        # Trials stores the results of all evaluations. fmin is run to search for the best n_estimators value based on
        # the objective function.
        trials = Trials()
        best = fmin(
            fn=objective,
            space=search_space,
            algo=tpe.suggest,
            max_evals=20,
            trials=trials
        )
        # Best found hyperparameters are logged for traceability.
        mlflow.log_params({"best_"+ name: v for name, v in best.items()})


def deploy_best_model():
    """
    This function finds the best performing model across all Hyperopt runs by comparing the F1 scores. The best-performing
    model is registered and first validated in the Staging stage. If the model achieves an F1 score higher than 0.80, it
    is promoted to the Production stage. The function returns the deployed model URI. To serve the production model,
    first set the MLflow tracking URI using: $env:MLFLOW_TRACKING_URI="http://127.0.0.1:8080" and then run:
    mlflow models serve -m "models:/best_model/Production" -p 5001 --no-conda
    """
    # MLflowClient is initialized and the experiment is fetched using its name.
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name("mlops_Project")
    # Fetched all three parent Hyperopt runs separately and combined them.
    run_svm = client.search_runs(
        experiment_ids=experiment.experiment_id,
        filter_string="tags.mlflow.runName = 'svm_model_hyperopt'"
    )
    run_dt = client.search_runs(
        experiment_ids=experiment.experiment_id,
        filter_string="tags.mlflow.runName = 'decision_tree_model_hyperopt'"
    )
    run_rf = client.search_runs(
        experiment_ids=experiment.experiment_id,
        filter_string="tags.mlflow.runName = 'random_forest_model_hyperopt'"
    )
    runs = run_svm + run_dt + run_rf
    # Each hyperopt run name is mapped to its best parameter key and model artifact name.
    metric_map = {
        "svm_model_hyperopt": ("best_C", "SVM_Model"),
        "decision_tree_model_hyperopt": ("best_max_depth", "Decision_Tree_Model"),
        "random_forest_model_hyperopt": ("best_n_estimators", "Random_Forest_Model")
    }

    best_f1 = 0
    best_run = None
    best_model = None
    # Maps model artifact name to its corresponding MLflow F1 metric key.
    f1_map = {
        "SVM_Model": "svm_f1",
        "Decision_Tree_Model": "decision_tree_f1",
        "Random_Forest_Model": "random_forest_f1"
    }

    # Iterates over each model's Hyperopt run and finds the best nested run based on the F1 score.
    for run in runs:
        run_name = run.data.tags.get("mlflow.runName")
        _, model_name = metric_map[run_name]
        f1_key = f1_map[model_name]
        # Fetched nested runs sorted by F1 score descending.
        nested_runs = client.search_runs(
            experiment_ids=experiment.experiment_id,
            filter_string=f"tags.mlflow.parentRunId = '{run.info.run_id}'",
            order_by=[f"metrics.{f1_key} DESC"]
        )
        # Updates the current best model if a higher F1 score is found.
        if nested_runs:
            f1 = nested_runs[0].data.metrics.get(f1_key)
            if f1 is not None and f1 > best_f1:
                best_f1 = f1
                best_run = nested_runs[0]
                best_model = model_name

    # Raises an error if no nested training runs are found.
    if best_run is None:
        raise RuntimeError("No nested runs!")
    # Constructs a URI pointing to the best model artifact stored within the selected MLflow run.
    model_uri = f"runs:/{best_run.info.run_id}/{best_model}"
    # Registered the best model in the MLflow Model Registry.
    mv = mlflow.register_model(model_uri, "best_model")
    # Transition to Staging first for validation before production deployment.
    client.transition_model_version_stage(
        name="best_model",
        version=mv.version,
        stage="Staging"
    )
    # Loaded the staged model and evaluated its F1 score before promoting it to Production.
    staging_model = mlflow.pyfunc.load_model(f"models:/best_model/Staging")
    staging_preds = staging_model.predict(x_test)
    staging_f1 = f1_score(y_test, staging_preds, zero_division=0)

    print("Staging Model F1:", staging_f1)
    # Promotes to Production only if the F1 score is higher than 0.80.
    if staging_f1 > 0.80:
        client.transition_model_version_stage(
            name="best_model",
            version=mv.version,
            stage="Production"
        )
        return "models:/best_model/Production", best_model
    else:
        # Keeps the model in Staging if it does not satisfy the production threshold.
        return "models:/best_model/Staging", best_model

def monitor_model(model_uri, best_model, n_batches=10, batch_size=5000):
    """
    This function monitors the deployed model's performance over data batches coming from the test set to simulate a
    real-world data stream. Accuracy, precision, recall, F1 score, and ROC-AUC are calculated for each batch and logged
    to MLflow with the corresponding step index. ROC-AUC is computed and logged when the model provides probability
    estimates through predict_proba or decision scores through decision_function. ROC-AUC drift is calculated only when
    all batches produce valid ROC-AUC values. Performance drift is measured for each metric by subtracting the average
    value of the last three batches from the average value of the first three batches, where a positive drift indicates
    performance degradation over time.
    """
    # Loaded the best performing model.
    loaded_model = mlflow.sklearn.load_model(model_uri)

    # Starts an MLflow run for monitoring and drift tracking.
    with mlflow.start_run(run_name="monitoring_model"):
        # Log the monitored model name and URI for traceability.
        mlflow.set_tag("monitored_model", model_uri)
        mlflow.set_tag("model_name", best_model)
        # Created empty lists for storing metric results.
        accuracy_results = []
        precision_results = []
        recall_results = []
        f1_results = []
        roc_auc_results = []

        for i in range(n_batches):
            # Sample a random batch from the test set to simulate incoming production data.
            indices = pd.Series(range(len(x_test))).sample(batch_size, random_state=i)
            # Feature (X) batch is extracted from test data according to selected indexes.
            x_batch = x_test.iloc[indices]
            # Target values (y) are extracted using the same indices and converted into a Numpy array.
            y_batch = y_test.iloc[indices].values
            # The deployed model makes predictions on the extracted x_batch data.
            predictions = loaded_model.predict(x_batch)
            # Accuracy, precision, recall, and F1 score are calculated. ROC-AUC is computed when the model provides
            # probability estimates or decision scores.
            accuracy = accuracy_score(y_batch, predictions)
            precision = precision_score(y_batch, predictions, zero_division=0)
            recall = recall_score(y_batch, predictions, zero_division=0)
            f1 = f1_score(y_batch, predictions, zero_division=0)
            roc_auc = None
            if hasattr(loaded_model, "predict_proba"):
                try:
                    y_score = loaded_model.predict_proba(x_batch)[:,1]
                    roc_auc = roc_auc_score(y_batch, y_score)
                except:
                    pass
            elif hasattr(loaded_model, "decision_function"):
                try:
                    y_score = loaded_model.decision_function(x_batch)
                    roc_auc = roc_auc_score(y_batch, y_score)
                except:
                    pass
            # Logged the calculated evaluation metrics with step index. ROC-AUC is logged if it is not None.
            mlflow.log_metric("accuracy", accuracy, step=i)
            mlflow.log_metric("precision", precision, step=i)
            mlflow.log_metric("recall", recall, step=i)
            mlflow.log_metric("f1_score", f1, step=i)
            if roc_auc is not None:
                mlflow.log_metric("roc_auc", roc_auc, step=i)

            print(f"Batch: {i+1}  Accuracy: {accuracy}  Precision: {precision}  Recall: {recall}  F1 Score: {f1}" + (f"  ROC-AUC: {roc_auc}" if roc_auc is not None else ""))
            # Appended the calculated accuracy, precision, recall, F1 score, and ROC-AUC to the corresponding list for
            # drift calculation.
            accuracy_results.append(accuracy)
            precision_results.append(precision)
            recall_results.append(recall)
            f1_results.append(f1)
            roc_auc_results.append(roc_auc)
        # Drift values are calculated by comparing the average metric values from the first three and last three
        # batches. ROC-AUC drift is calculated only if None does not exist on the result list.
        accuracy_beginning_avg = sum(accuracy_results[:3])/3
        accuracy_last_avg = sum(accuracy_results[-3:])/3
        accuracy_drift = accuracy_beginning_avg - accuracy_last_avg
        precision_beginning_avg = sum(precision_results[:3])/3
        precision_last_avg = sum(precision_results[-3:])/3
        precision_drift = precision_beginning_avg - precision_last_avg
        recall_beginning_avg = sum(recall_results[:3])/3
        recall_last_avg = sum(recall_results[-3:])/3
        recall_drift = recall_beginning_avg - recall_last_avg
        f1_beginning_avg = sum(f1_results[:3])/3
        f1_last_avg = sum(f1_results[-3:])/3
        f1_drift = f1_beginning_avg - f1_last_avg
        if None not in roc_auc_results:
            roc_auc_beginning_avg = sum(roc_auc_results[:3]) / 3
            roc_auc_last_avg = sum(roc_auc_results[-3:]) / 3
            roc_auc_drift = roc_auc_beginning_avg - roc_auc_last_avg
            mlflow.log_metric("roc_auc_drift", roc_auc_drift)
        # All computed drift metrics are logged to MLflow for monitoring.
        mlflow.log_metric("accuracy_drift", accuracy_drift)
        mlflow.log_metric("precision_drift", precision_drift)
        mlflow.log_metric("recall_drift", recall_drift)
        mlflow.log_metric("f1_drift", f1_drift)

# Run all three models, deploy the best performing model, and monitor it.
svm_model()
decision_tree_model()
random_forest_model()
model_uri, best_model = deploy_best_model()
monitor_model(model_uri, best_model)
