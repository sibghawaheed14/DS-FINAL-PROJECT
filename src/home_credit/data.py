"""Validated acquisition and immutable stratified partitions."""
from pathlib import Path
import hashlib
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42

def validate_inputs(train, inference, strict=True):
    if 'TARGET' not in train or 'TARGET' in inference:
        raise ValueError('Only the labelled training table must contain TARGET')
    if train.TARGET.isna().any() or set(train.TARGET.unique()) != {0,1}:
        raise ValueError('TARGET must contain both binary classes without nulls')
    if set(train.columns)-{'TARGET'} != set(inference.columns):
        raise ValueError('Training and inference predictor schemas differ')
    for name, frame in [('train',train),('inference',inference)]:
        if 'SK_ID_CURR' not in frame or frame.SK_ID_CURR.isna().any() or not frame.SK_ID_CURR.is_unique:
            raise ValueError(f'{name}: application IDs must be present and unique')
    if set(train.SK_ID_CURR) & set(inference.SK_ID_CURR):
        raise ValueError('Labelled and inference IDs overlap')
    if strict and (train.shape != (307511,122) or inference.shape != (48744,121)):
        raise ValueError(f'Unexpected supplied file shapes: {train.shape}, {inference.shape}')
    return {'train_shape':list(train.shape),'inference_shape':list(inference.shape),
            'target_counts':{str(k):int(v) for k,v in train.TARGET.value_counts().items()}}


def split_data(frame, seed=SEED):
    development, rest = train_test_split(frame, test_size=.4, stratify=frame.TARGET, random_state=seed)
    validation, test = train_test_split(rest, test_size=.5, stratify=rest.TARGET, random_state=seed)
    parts = {'development':development.copy(),'validation':validation.copy(),'test':test.copy()}
    identifiers = [set(p.SK_ID_CURR) for p in parts.values()]
    if identifiers[0]&identifiers[1] or identifiers[0]&identifiers[2] or identifiers[1]&identifiers[2]:
        raise RuntimeError('Partition overlap')
    return parts


def file_hash(path):
    h = hashlib.sha256()
    with open(path,'rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def load_inputs(data_dir, strict=True):
    root = Path(data_dir)
    train = pd.read_csv(root/'application_train.csv')
    inference = pd.read_csv(root/'application_test.csv')
    manifest = validate_inputs(train,inference,strict)
    manifest['files'] = {p.name:{'bytes':p.stat().st_size,'sha256':file_hash(p)} for p in root.glob('*.csv')}
    dictionary = pd.read_csv(root/'HomeCredit_columns_description.csv',encoding='cp1252')
    manifest['dictionary_shape'] = list(dictionary.shape)
    manifest['source'] = 'User-supplied files; stated assignment source is GCR, not independently verified.'
    return train,inference,dictionary,manifest
