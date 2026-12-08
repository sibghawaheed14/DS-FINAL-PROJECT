import pandas as pd
from home_credit.eda import risk_table


def test_risk_rates_keep_missing_group_and_actual_denominators():
    frame = pd.DataFrame({'GROUP':['A','A','A','B',None], 'TARGET':[1,0,0,1,0]})
    table = risk_table(frame,'GROUP').set_index('GROUP')
    assert table.loc['A','count'] == 3
    assert table.loc['A','defaults'] == 1
    assert abs(table.loc['A','default_rate']-1/3) < 1e-12
    assert table.loc['Missing','count'] == 1
    assert table['count'].sum() == 5
