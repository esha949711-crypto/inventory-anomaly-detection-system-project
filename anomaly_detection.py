"""Unsupervised inventory anomaly models and business explanations."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest


def fit_models(X, random_state=42):
    isolation_forest = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=random_state,
        n_jobs=-1,
    ).fit(X)
    # Keep score scaling fixed so training and uploaded records are comparable.
    training_scores = -isolation_forest.score_samples(X)
    pca = PCA(n_components=2, random_state=random_state).fit(X)
    score_lower, score_upper = np.percentile(training_scores, [1, 99])
    return {
        "isolation_forest": isolation_forest,
        "pca": pca,
        "score_lower": float(score_lower),
        "score_upper": float(score_upper),
    }


def score_models(models, X):
    raw_score = -models["isolation_forest"].score_samples(X)
    score = np.clip(
        (raw_score - models["score_lower"])
        / (models["score_upper"] - models["score_lower"] + 1e-9),
        0,
        1,
    )
    pca_xy = models["pca"].transform(X)
    return {
        "anomaly_score": score,
        "isolation_forest_score": score,
        "pca_1": pca_xy[:, 0],
        "pca_2": pca_xy[:, 1],
    }


def explain_record(row):
    reasons = []
    if row.get("Stock_to_Sales_Ratio", 0) >= 8: reasons.append("stock is high relative to daily sales")
    if row.get("Stock_to_Sales_Ratio", 0) <= 1.5 and row.get("Units Sold", 0) > 0: reasons.append("stock coverage is low relative to sales")
    if row.get("Units Sold", 0) > row.get("Demand Forecast", 0) * 1.45: reasons.append("sales are much higher than forecast")
    if row.get("Units Sold", 0) < row.get("Demand Forecast", 0) * 0.45: reasons.append("sales are much lower than forecast")
    if row.get("Order_to_Sales_Ratio", 0) >= 3: reasons.append("order quantity is large relative to sales")
    if abs(row.get("Demand_Change", 0)) > max(20, row.get("Rolling_Sales_Average", 0) * 0.75): reasons.append("demand changed sharply versus the previous observation")
    if row.get("Days_of_Inventory", 0) > 30: reasons.append("inventory has unusually long coverage")
    if row.get("Price_Gap", 0) > 20: reasons.append("price is notably above competitor pricing")
    if not reasons: reasons.append("the inventory pattern differs from learned normal behavior")
    return "; ".join(reasons[:3])


def recommend_action(row):
    if row.get("Stock_to_Sales_Ratio", 0) >= 8: return "Investigate overstock and review replenishment plan."
    if row.get("Stock_to_Sales_Ratio", 0) <= 1.5 and row.get("Units Sold", 0) > 0: return "Review replenishment requirement and stockout risk."
    if row.get("Order_to_Sales_Ratio", 0) >= 3: return "Review purchase/order quantity against demand."
    if row.get("Days_of_Inventory", 0) > 30: return "Investigate slow-moving or aging inventory."
    if abs(row.get("Demand_Change", 0)) > max(20, row.get("Rolling_Sales_Average", 0) * 0.75): return "Validate demand change and adjust planning assumptions."
    return "Review record with the warehouse or supply-chain owner."
