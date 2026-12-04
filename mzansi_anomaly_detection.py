
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors, LocalOutlierFactor
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


class MzansiAnomalyDetector:
    def __init__(self, X_scaled):
        self.X = X_scaled

    def tune_dbscan_epsilon(self, k=5):
        """Computes k-nearest neighbor distances for the K-Distance graph."""

        # Initialise the nearest neighbors model
        neighbors = NearestNeighbors(n_neighbors=k)

        # Fit the model
        neighbors.fit(self.X)

        # Calculate distances and neighbor indices
        distances, indices = neighbors.kneighbors(self.X)

        # Extract distances to the k-th neighbor
        k_distances = distances[:, -1]

        # Sort distances in descending order
        sorted_distances = np.sort(k_distances)[::-1]

        # Display results
        print("Number of neighbors:", k)
        print("K-Distance array shape:", sorted_distances.shape)

        return sorted_distances


    def detect_global_anomalies(self, contamination=0.05):
        """Uses Isolation Forest to flag extreme global outliers."""

        # Initialise the Isolation Forest model
        model = IsolationForest(
            contamination=contamination,
            random_state=42
        )

        # Fit the model and predict anomaly labels
        labels = model.fit_predict(self.X)

        # Extract raw anomaly scores
        scores = model.decision_function(self.X)

        # Display the results
        print("Contamination:", contamination)
        print("Global anomalies:", np.sum(labels == -1))
        print("Normal customers:", np.sum(labels == 1))
        print("Anomaly scores shape:", scores.shape)

        return labels, scores


    def detect_local_anomalies(self, n_neighbors=20):
        """Uses Local Outlier Factor to detect contextual anomalies."""

        # Initialise the Local Outlier Factor model
        model = LocalOutlierFactor(
            n_neighbors=n_neighbors,
            novelty=False
        )

        # Fit the model and predict anomaly labels
        labels = model.fit_predict(self.X)

        # Extract local outlier scores
        scores = model.negative_outlier_factor_

        # Display the results
        print("Number of neighbors:", n_neighbors)
        print("Local anomalies:", np.sum(labels == -1))
        print("Normal customers:", np.sum(labels == 1))
        print("LOF scores shape:", scores.shape)

        return labels, scores


    def calibrate_contamination(self, scores, target_fpr=0.05):
        """Calculates an anomaly threshold for the target false-positive rate."""

        # Convert scores to a NumPy array
        scores = np.asarray(scores)

        # Validate the input parameters
        if not 0 < target_fpr < 1:
            raise ValueError("target_fpr must be between 0 and 1.")

        if scores.size == 0:
            raise ValueError("Anomaly scores cannot be empty.")

        # Sort anomaly scores in ascending order
        sorted_scores = np.sort(scores)

        # Calculate the cutoff percentile
        cutoff = np.percentile(
            sorted_scores,
            target_fpr * 100
        )

        # Display calibration results
        print("Target false-positive rate:", target_fpr)
        print("Calibrated threshold:", cutoff)

        return cutoff


if __name__ == "__main__":

    # Load the customer dataset
    df = pd.read_csv("mzansi_customers.csv")

    print("Dataset loaded successfully.")
    print("Original dataset shape:", df.shape)

    # Select numerical features
    features = [
        'age',
        'income_zar',
        'stokvel_contribution_zar',
        'mobile_money_txns',
        'avg_txn_value_zar',
        'credit_proxy_score',
        'account_balance_zar',
        'product_holdings'
    ]

    # Handle missing values
    X = df[features].copy()
    X = X.fillna(X.median())

    # Scale numerical features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    assert np.isfinite(X_scaled).all()

    print("\nPreprocessing completed successfully.")
    print("Scaled dataset shape:", X_scaled.shape)

    # Initialise anomaly detector
    detector = MzansiAnomalyDetector(X_scaled)

    # TODO 1: K-Distance calculation
    print("\n--- DBSCAN Epsilon Tuning ---")
    k_distances = detector.tune_dbscan_epsilon(k=5)

    print("Maximum K-Distance:", k_distances.max())
    print("Minimum K-Distance:", k_distances.min())
    print("First 10 distances:", k_distances[:10])

    # TODO 2: Global anomaly detection
    print("\n--- Isolation Forest ---")
    global_labels, global_scores = (
        detector.detect_global_anomalies(contamination=0.05)
    )

    # TODO 3: Local anomaly detection
    print("\n--- Local Outlier Factor ---")
    local_labels, local_scores = (
        detector.detect_local_anomalies(n_neighbors=20)
    )

    # TODO 4: Contamination calibration
    print("\n--- Contamination Calibration ---")

    global_cutoff = detector.calibrate_contamination(
        global_scores,
        target_fpr=0.05
    )

    local_cutoff = detector.calibrate_contamination(
        local_scores,
        target_fpr=0.05
    )

    # Apply calibrated thresholds
    calibrated_global = np.where(
        global_scores < global_cutoff, -1, 1
    )

    calibrated_local = np.where(
        local_scores < local_cutoff, -1, 1
    )

    # Assign anomaly results to customer records
    df['global_anomaly'] = global_labels
    df['global_score'] = global_scores
    df['local_anomaly'] = local_labels
    df['local_score'] = local_scores
    df['calibrated_global'] = calibrated_global
    df['calibrated_local'] = calibrated_local

    # Display anomaly summary
    print("\n--- Anomaly Detection Summary ---")

    print("Total customers:", len(df))

    print("Global anomalies:",
          np.sum(global_labels == -1))

    print("Local anomalies:",
          np.sum(local_labels == -1))

    print("Anomalies detected by both methods:",
          np.sum((global_labels == -1) &
                 (local_labels == -1)))

    print("Calibrated global threshold:", global_cutoff)
    print("Calibrated local threshold:", local_cutoff)

    print("Calibrated global anomalies:",
          np.sum(calibrated_global == -1))

    print("Calibrated local anomalies:",
          np.sum(calibrated_local == -1))

    # Final validation checks
    assert k_distances.shape == (len(df),)
    assert np.all(np.diff(k_distances) <= 0)
    assert np.isfinite(k_distances).all()

    assert global_labels.shape == (len(df),)
    assert global_scores.shape == (len(df),)

    assert local_labels.shape == (len(df),)
    assert local_scores.shape == (len(df),)

    assert np.isin(global_labels, [-1, 1]).all()
    assert np.isin(local_labels, [-1, 1]).all()

    assert np.isfinite(global_scores).all()
    assert np.isfinite(local_scores).all()

    assert np.isfinite(global_cutoff)
    assert np.isfinite(local_cutoff)

    assert np.isclose(
        global_cutoff,
        np.percentile(global_scores, 5)
    )

    assert np.isclose(
        local_cutoff,
        np.percentile(local_scores, 5)
    )

    print("\nAll validation checks passed.")
    print("Phase 3 completed successfully!")
