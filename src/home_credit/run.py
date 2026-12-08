"""CLI orchestration. Reproduce full experiments or isolated smoke runs."""
from pathlib import Path
import argparse
import json
import time
import platform
import importlib.metadata
import pandas as pd
from .data import load_inputs,split_data,SEED
from .preprocessing import RowFeatures
from .eda import audit_data
from .modeling import fit_and_evaluate


def run_project(data_dir,output_dir='reports',work_dir='data/processed',smoke=False,reuse_audit=False,prepare_only=False):
    started = time.perf_counter()
    output,work = Path(output_dir),Path(work_dir)
    if smoke and output.name!='smoke':
        output = output/'smoke'
        work = work/'smoke'
    output.mkdir(parents=True,exist_ok=True)
    work.mkdir(parents=True,exist_ok=True)
    train,inference,dictionary,manifest = load_inputs(data_dir)
    if smoke:
        from sklearn.model_selection import train_test_split
        train,_ = train_test_split(train,train_size=3000,stratify=train.TARGET,random_state=SEED)
        inference = inference.head(200).copy()
    parts = split_data(train)
    manifest['split'] = {name:{'rows':len(frame),'positive':int(frame.TARGET.sum())} for name,frame in parts.items()}
    manifest['smoke'] = smoke
    manifest['seed'] = SEED
    previous_path = output/'input_manifest.json'
    previous = json.loads(previous_path.read_text(encoding='utf8')) if previous_path.exists() else None
    if reuse_audit and (not previous or previous['files']!=manifest['files'] or previous['split']!=manifest['split'] or not (output/'audit.json').exists()):
        raise ValueError('Cannot reuse audit without matching input hashes, partitions and saved audit')
    previous_path.write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print('Verified partition sizes:',manifest['split'],flush=True)
    if not reuse_audit:
        audit_data(train,parts['development'],output)
        for name,frame in parts.items():
            clean = RowFeatures().fit_transform(frame)
            clean['SK_ID_CURR'],clean['TARGET'] = frame.SK_ID_CURR.to_numpy(),frame.TARGET.to_numpy()
            clean.to_csv(work/f'{name}_cleaned.csv.gz',index=False,compression='gzip')
        print('Audit and row-wise cleaned split exports complete',flush=True)
    if prepare_only:
        return manifest
    result = fit_and_evaluate(parts,inference,work,output,manifest,smoke)
    result.update({'elapsed_seconds':time.perf_counter()-started,'python_version':platform.python_version(),
                   'versions':{name:importlib.metadata.version(name) for name in ['numpy','pandas','scikit-learn','scipy','statsmodels']},
                   'split':manifest['split'],'source_inputs':manifest['files']})
    (output/'results.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    submission = {'data_directory':str(Path(data_dir).resolve()),'processed_directory':str(work.resolve()),
                  'files':[{'name':p.name,'bytes':p.stat().st_size} for p in work.glob('*') if p.is_file()],
                  'public_report':str((output/'final_report.pdf').resolve()),'human_actions':['Confirm actual member contributions','Submit files on GCR','Present viva']}
    (work/'submission_manifest.json').write_text(json.dumps(submission,indent=2),encoding='utf8')
    print('COMPLETE:',result['winner'],'elapsed seconds:',round(result['elapsed_seconds'],1),flush=True)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir',default='data/raw')
    parser.add_argument('--work-dir',default='data/processed')
    parser.add_argument('--output-dir',default='reports')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--reuse-audit',action='store_true')
    parser.add_argument('--prepare-only',action='store_true')
    args = parser.parse_args()
    run_project(args.data_dir,args.output_dir,args.work_dir,args.smoke,args.reuse_audit,args.prepare_only)
