"""Probability contracts and validation-only decision thresholds."""
from pathlib import Path
import json
import numpy as np
from sklearn.metrics import (roc_auc_score,average_precision_score,precision_recall_curve,
    precision_score,recall_score,f1_score,log_loss,brier_score_loss,confusion_matrix)


def _validated(y,p):
    y,p = np.asarray(y),np.asarray(p,dtype=float)
    if y.ndim!=1 or p.ndim!=1 or len(y)!=len(p) or not len(y):
        raise ValueError('Labels and probabilities must be equal-length nonempty vectors')
    if set(np.unique(y)) != {0,1}:
        raise ValueError('Evaluation requires both binary classes')
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError('Classifier probabilities must be finite and in [0,1]')
    return y,p


def select_threshold(y,p):
    y,p = _validated(y,p)
    precision,recall,thresholds = precision_recall_curve(y,p)
    f1 = np.divide(2*precision[:-1]*recall[:-1],precision[:-1]+recall[:-1],out=np.zeros(len(thresholds)),where=(precision[:-1]+recall[:-1])>0)
    best = np.flatnonzero(np.isclose(f1,f1.max(),rtol=0,atol=1e-12))[-1]
    return float(thresholds[best])


def score_predictions(y,p,threshold):
    y,p = _validated(y,p)
    if not 0<=threshold<=1:
        raise ValueError('Threshold must be in [0,1]')
    predicted = p>=threshold
    return {'roc_auc':float(roc_auc_score(y,p)),'average_precision':float(average_precision_score(y,p)),
            'precision':float(precision_score(y,predicted,zero_division=0)),
            'recall':float(recall_score(y,predicted,zero_division=0)),
            'f1':float(f1_score(y,predicted,zero_division=0)),
            'log_loss':float(log_loss(y,p,labels=[0,1])), 'brier':float(brier_score_loss(y,p)),
            'confusion_matrix':confusion_matrix(y,predicted,labels=[0,1]).tolist()}


def load_checkpoint(path,fingerprint):
    path = Path(path)
    if not path.exists():
        return None
    value = json.loads(path.read_text(encoding='utf8'))
    if value.get('fingerprint') != fingerprint:
        raise ValueError(f'Checkpoint {path.name} has different input, code, or configuration; use a new output directory')
    return value
