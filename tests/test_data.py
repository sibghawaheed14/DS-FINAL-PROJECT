import numpy as np
import pandas as pd
import pytest
from home_credit.data import validate_inputs, split_data


def sample_frame():
    return pd.DataFrame({'SK_ID_CURR': range(1000), 'TARGET': [0]*900+[1]*100, 'AMT_CREDIT': np.arange(1000)})


def test_split_has_disjoint_ids_and_preserves_classes():
    parts = split_data(sample_frame())
    assert {k: len(v) for k,v in parts.items()} == {'development':600,'validation':200,'test':200}
    sets = [set(x.SK_ID_CURR) for x in parts.values()]
    assert not (sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    assert [int(x.TARGET.sum()) for x in parts.values()] == [60,20,20]


def test_schema_rejects_duplicate_ids_and_labelled_inference():
    train = sample_frame()
    inference = train.drop(columns='TARGET').assign(SK_ID_CURR=lambda x: x.SK_ID_CURR+1000)
    assert validate_inputs(train, inference, strict=False)['train_shape'] == [1000,3]
    with pytest.raises(ValueError):
        validate_inputs(train, train, strict=False)
    train.loc[1,'SK_ID_CURR'] = 0
    with pytest.raises(ValueError):
        validate_inputs(train, inference, strict=False)
