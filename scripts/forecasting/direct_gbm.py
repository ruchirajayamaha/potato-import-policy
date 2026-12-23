"""Direct multi-step gradient boosting: one regressor per forecast horizon."""
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


class DirectGBMForecaster:
    """Fit a separate scikit-learn gradient-boosting regressor at each horizon."""
    def __init__(self, max_depth=6, n_estimators=500, learning_rate=0.05,
                 subsample=0.8, lags=None, use_harmonics=True):
        self.params = {
            'max_depth': max_depth,
            'n_estimators': n_estimators,
            'learning_rate': learning_rate,
            'subsample': subsample,
            'random_state': 42
        }
        self.lags = lags if lags is not None else [0, 1, 2, 3, 5, 11]
        self.use_harmonics = use_harmonics
        self.models = {}

    def _build_features(self, y, idx, h):
        """Build feature matrix with:
        - Month harmonics (k=1,2): sin(2*pi*k*month/12), cos(2*pi*k*month/12)
        - Own lags: y[idx-l] for l in self.lags
        - Same-calendar-month mean of past years
        - Trailing 12-month mean over [idx-11, idx], using no later values
        """
        features = []

        target_month = (idx + h) % 12

        if self.use_harmonics:
            for k in [1, 2]:
                features.append(np.sin(2 * np.pi * k * target_month / 12))
                features.append(np.cos(2 * np.pi * k * target_month / 12))

        for l in self.lags:
            lag_idx = idx - l
            if lag_idx >= 0:
                features.append(y[lag_idx])
            else:
                features.append(np.nan)

        same_months = [y[i] for i in range(target_month, idx + 1, 12)]
        if len(same_months) > 0:
            features.append(np.mean(same_months))
        else:
            features.append(np.nan)

        if idx >= 11:
            features.append(np.mean(y[idx-11:idx+1]))
        else:
            features.append(np.nan)

        return np.array(features)

    def fit(self, y, h_max):
        """Fit one gradient-boosting model per horizon."""
        self.models = {}
        n = len(y)
        max_lag = max(self.lags, default=0)
        min_idx = max(max_lag, 11)

        for h in range(1, h_max + 1):
            X, Y = [], []
            for idx in range(min_idx, n - h):
                X.append(self._build_features(y, idx, h))
                Y.append(y[idx + h])

            X, Y = np.array(X), np.array(Y)

            col_means = None
            if len(X) > 0 and np.isnan(X).any():
                col_means = np.nanmean(X, axis=0)
                col_means[np.isnan(col_means)] = 0
                inds = np.where(np.isnan(X))
                X[inds] = np.take(col_means, inds[1])

            mod = GradientBoostingRegressor(**self.params)
            if len(X) > 0:
                mod.fit(X, Y)
            self.models[h] = (mod, col_means)

        return self

    def predict(self, y_train, h_max):
        """Direct h-step forecast."""
        idx = len(y_train) - 1
        preds = []
        for h in range(1, h_max + 1):
            x = self._build_features(y_train, idx, h).reshape(1, -1)
            mod, col_means = self.models[h]
            if np.isnan(x).any() and col_means is not None:
                inds = np.where(np.isnan(x))
                x[inds] = np.take(col_means, inds[1])
            # A horizon without training rows falls back to the last observed value.
            if hasattr(mod, 'estimators_'):
                preds.append(mod.predict(x)[0])
            else:
                preds.append(y_train[-1])
        return np.array(preds)

    def fit_predict(self, y_train, h):
        self.fit(y_train, h)
        return self.predict(y_train, h)
