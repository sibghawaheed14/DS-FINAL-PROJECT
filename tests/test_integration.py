import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from home_credit.modeling import candidate_models, model_input
from home_credit.evaluation import score_predictions


def test_every_required_algorithm_fits_real_data_and_classifier_probabilities_are_valid():
    x,y = make_classification(n_samples=160,n_features=8,n_informative=5,random_state=42)
    train,test,y_train,y_test = train_test_split(x,y,stratify=y,random_state=42)
    groups = set()
    for group,tag,model in candidate_models(smoke=True):
        groups.add(group)
        model.fit(model_input(model,train),y_train)
        if group=='OLS diagnostic':
            assert np.isfinite(model.predict(test)).all()
        else:
            p = model.predict_proba(model_input(model,test))[:,1]
            metrics = score_predictions(y_test,p,.5)
            assert 0<=metrics['roc_auc']<=1
    assert groups == {'OLS diagnostic','Logistic weak','Logistic L2','Logistic L1','Decision Tree','Random Forest','Histogram Boosting'}
