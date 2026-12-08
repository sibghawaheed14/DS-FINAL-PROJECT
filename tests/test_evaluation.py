import json
import numpy as np
import pytest
from home_credit.evaluation import select_threshold, score_predictions, load_checkpoint


def test_threshold_optimizes_validation_f1_and_metrics_match_hand_calculation():
    y = np.array([0,0,1,1]); p = np.array([.1,.4,.35,.8])
    assert select_threshold(y,p) == .35
    m = score_predictions(y,p,.5)
    assert m['roc_auc'] == .75
    assert m['precision'] == 1.
    assert m['recall'] == .5
    assert abs(m['f1']-2/3) < 1e-12
    assert abs(m['brier']-.158125) < 1e-12
    assert m['confusion_matrix'] == [[2,0],[1,1]]


def test_constant_scores_and_invalid_probability_contract():
    assert select_threshold([0,1],[.2,.2]) == .2
    with pytest.raises(ValueError):
        score_predictions([0,1],[-.2,1.2],.5)
    with pytest.raises(ValueError):
        select_threshold([0,0],[.2,.3])


def test_cached_experiments_reject_different_inputs_or_configuration(tmp_path):
    path = tmp_path/'checkpoint.json'
    path.write_text(json.dumps({'fingerprint':'old','value':1}))
    with pytest.raises(ValueError):
        load_checkpoint(path,'different')
    assert load_checkpoint(path,'old')['value'] == 1
    assert load_checkpoint(tmp_path/'absent.json','old') is None
