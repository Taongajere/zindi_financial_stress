import numpy as np
from sklearn.metrics import log_loss, roc_auc_score


def zindi_score(y_true, p):
    p = np.clip(p, 0.001, 0.999)
    ll = log_loss(y_true, p)
    auc = roc_auc_score(y_true, p)
    ll_score = max(0, 1 - ll/0.595)
    score = 0.6 * ll_score + 0.4 * auc
    return {"log_loss": round(ll, 4), "auc": round(auc, 4), "score": round(score, 4)}