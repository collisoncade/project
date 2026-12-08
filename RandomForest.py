"""Configurable scikit-learn Random Forest factory."""
from sklearn.ensemble import RandomForestClassifier


def make_random_forest(n_estimators=100, max_depth=None, min_samples_split=2,
                       min_samples_leaf=1, max_features="sqrt", class_weight="balanced",
                       random_state=42, n_jobs=-1):
    return RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth,
        min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
        max_features=max_features, class_weight=class_weight,
        random_state=random_state, n_jobs=n_jobs)
