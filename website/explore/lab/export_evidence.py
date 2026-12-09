"""Export existing sealed research; never fit or evaluate a model."""
import hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]; LOCAL=ROOT/'aml-insight-git'; PUB=ROOT/'aml-insight-publish'
SOURCES={}
def source(path):
    SOURCES[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    return path

def read(path):return json.loads(source(path).read_text())
def csv(path):return pd.read_csv(source(path))
def write(name,obj):
    (HERE/name).write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False))

f=pd.read_parquet(source(LOCAL/'data/processed/research_extension_20261123/full.parquet')).sort_values('nodeid')
cols=read(PUB/'app/assets/research/E1-S2-seed0/columns.json')
features=f[['nodeid',*cols]].values.tolist()
splits={};prep={};training={};xgb={}
for seed in range(5):
    run=LOCAL/f'experiments/research-extension-20261123/gnn-full-seed{seed}'
    manifest=read(run/'manifest.json')
    old=read(PUB/f'app/assets/research/E1-S2-seed{seed}/manifest.json')
    assert all(manifest[k]==old[k] for k in manifest)
    splits[str(seed)]=manifest
    z=np.load(source(run/'preprocess.npz'));prep[str(seed)]={k:z[k].tolist() for k in z.files}
    idx=f.set_index('nodeid').loc[manifest['train'],cols].to_numpy();logs=np.sign(idx)*np.log1p(np.abs(idx))
    np.testing.assert_allclose(logs.mean(0),z['mean'],atol=1e-10)
    np.testing.assert_allclose(logs.std(0),z['std'],atol=1e-10)
    training[str(seed)]=read(run/'selection.json')
    xgb[str(seed)]=read(PUB/f'app/assets/research/E1-S2-seed{seed}/selection.json')
quality=csv(PUB/'reports/research_extension_2026-11-23/data_quality.csv').to_dict('records')
write('process.json',{'columns':cols,'features':features,'splits':splits,'preprocess':prep,'quality':quality,'versions':{'features':'2026-11-23 / S2 / full','split':'E1 and follow-up share account IDs','caseEvaluation':'2026-11-16 / E1 S1,S2 / GraphSAGE 500 epochs','training':'2026-11-23 exploratory / S2 / GraphSAGE 200 epochs'}})
write('training.json',{'gnn':training,'xgb_e1':xgb})
evaldata={}
for setting in ['S1','S2']:
    evaldata[setting]={}
    for seed in range(5):
        run=PUB/f'app/assets/research/E1-{setting}-seed{seed}'
        pred=csv(run/'predictions.csv')
        columns=['nodeid','isFraud','graphsage_score','graphsage_pred','xgboost_score','xgboost_pred','rule_based_score','rule_based_pred']
        evaldata[setting][str(seed)]={'columns':columns,'rows':pred[columns].values.tolist(),'metrics':read(run/'metrics.json')['models']}
write('evaluation.json',evaldata)
r=PUB/'reports/research_extension_2026-11-23/gnn_explanations'
selection=read(r/'case_selection.json');shap=csv(r/'paired_xgb_shap.csv').set_index('nodeid');mask=csv(r/'masking.csv');stability=csv(r/'stability.csv');explain=[]
for c in selection['cases']:
    id=c['nodeid'];item={**c,'shap':shap.loc[id].to_dict(),'masking':mask[mask.nodeid==id].to_dict('records'),'stability':stability[stability.nodeid==id].to_dict('records'),'edgeMasks':{}}
    for seed in range(3):
        df=csv(r/f'{id}/edge_mask_seed{seed}.csv')
        # Show highest directed scores only; do not equate this list with the pair-mask intervention.
        item['edgeMasks'][str(seed)]=df.sort_values('importance',ascending=False).head(20).to_dict('records')
    explain.append(item)
write('explanations.json',{'selection':selection,'cases':explain,'receipt':read(r/'receipt.json')})
write('sources.json',{'files':SOURCES,'description':'Local export of existing files. Hashes establish consistency, not independent authenticity. No training or test re-finalization performed.'})
files={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in ['process.json','training.json','evaluation.json','explanations.json','sources.json']}
files['../network.json']=hashlib.sha256((HERE.parent/'network.json').read_bytes()).hexdigest()
write('assets.json',files)
print('Exported',len(features),'feature rows;',len(evaldata)*5,'sealed evaluation runs; 5 training runs × 3 candidates × 200 epochs;',len(explain),'explanation cases.')
