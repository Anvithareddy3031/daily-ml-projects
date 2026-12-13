"""Online conformal methods implemented from scratch (numpy). All take absolute-residual
scores s_t = |y_t - yhat_t| revealed one step after prediction and return interval half-widths."""
import numpy as np

def conformal_quantile(scores, level, weights=None):
    """Finite-sample-corrected (weighted) empirical quantile. level>=1 -> +inf, <=0 -> 0."""
    scores = np.asarray(scores, float)
    n = len(scores)
    if level >= 1: return np.inf
    if level <= 0: return 0.0
    if weights is None:
        k = int(np.ceil((n + 1) * level))
        if k > n: return np.inf
        return np.sort(scores)[k - 1]
    w = np.asarray(weights, float)
    o = np.argsort(scores); s = scores[o]; w = w[o]
    cw = np.cumsum(w) / (w.sum() + w.max())   # mass of test point (max weight) put at +inf
    idx = np.searchsorted(cw, level)
    return s[idx] if idx < n else np.inf

def gaussian_halfwidth(abs_residuals, z=1.6449):
    """z * residual RMS. The input is |y - yhat|, whose std is NOT the residual std."""
    return z * np.sqrt(np.mean(np.square(abs_residuals)))

def run_static(cal, test, alpha):
    q = conformal_quantile(cal, 1 - alpha)
    return np.full(len(test), q)

def run_rolling(cal, test, alpha, window):
    hist = list(cal); out = np.empty(len(test))
    for t, s in enumerate(test):
        out[t] = conformal_quantile(hist[-window:], 1 - alpha); hist.append(s)
    return out

def run_decay(cal, test, alpha, decay):
    """Exponentially weighted conformal quantile (recent scores weigh more)."""
    hist = list(cal); out = np.empty(len(test))
    for t, s in enumerate(test):
        n = len(hist); w = decay ** np.arange(n - 1, -1, -1)
        out[t] = conformal_quantile(hist, 1 - alpha, w); hist.append(s)
    return out

def run_aci(cal, test, alpha, gamma, window=None, cap=None):
    """Adaptive conformal inference (Gibbs & Candes 2021): alpha_{t+1}=alpha_t+gamma(alpha-err_t).
    window: use only the last `window` scores for the quantile (None = all)."""
    hist = list(cal); a = alpha; out = np.empty(len(test))
    for t, s in enumerate(test):
        h = hist if window is None else hist[-window:]
        q = conformal_quantile(h, 1 - a)
        if not np.isfinite(q): q = cap if cap is not None else 2 * max(h)
        out[t] = q
        err = float(s > q); a = a + gamma * (alpha - err); hist.append(s)
    return out

def evaluate(y, yhat, width, burn=0):
    cov = (np.abs(y - yhat) <= width).astype(float)
    return dict(coverage=cov.mean(), width=2 * width.mean(),
                worst_window_cov=min(cov[i:i+250].mean() for i in range(0, len(cov) - 249, 125)))
