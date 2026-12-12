"""Verify website evidence against the group's existing research files; never train."""
import csv, hashlib, json, math, zipfile
from collections import Counter, defaultdict
from pathlib import Path
SITE = Path(__file__).resolve().parents[1]
ROOT = next((p for p in [SITE.parent, SITE.parent.parent] if (p / "aml-insight-git").is_dir()), SITE.parent)
RESEARCH = ROOT / 'aml-insight-git'
PUB = ROOT / 'aml-insight-publish'
def read(p): return json.loads(p.read_text())
def rows(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
checks=[]
def check(name, condition):
    if not condition: raise AssertionError(name)
    checks.append(name)
raw=RESEARCH/'data/raw/20K_fanin200cycle200'
tx=rows(raw/'transactions.csv'); nodes=rows(raw/'nodes.csv')
network=read(SITE/'explore/network.json')
expected=Counter((int(r['sourceNodeId']),int(r['targetNodeId']),float(r['value']),int(r['time'])) for r in tx)
check('120,558 network transactions match raw rows including duplicates', Counter(map(tuple,network['edges']))==expected)
check('20,000 account labels match raw nodes',network['nodes']==[[int(r['nodeid']),int(r['isFraud'])] for r in nodes])
for p,h in read(SITE/'explore/lab/sources.json')['files'].items():check('Research source hash: '+p,sha(ROOT/p)==h)
for p,h in read(SITE/'explore/lab/assets.json').items():check('Website evidence hash: '+p,sha(SITE/'explore/lab'/p)==h)
all_metrics=rows(RESEARCH/'reports/research_extension_2026-11-23/all_metrics.csv')
data=read(SITE/'explore/data.json')
check('85 research metric rows match archived report',data['metrics']==all_metrics)
# The new tool homepage has no standalone evidence.json export.
with zipfile.ZipFile(SITE/'explore/overview/research-sources.zip') as archive:
    for name,h in json.loads(archive.read('sha256.json')).items():
        check('Downloadable source and repository agree: '+name, hashlib.sha256(archive.read(name)).hexdigest()==h==sha(PUB/name))
for name in ['three_windows.py','export_followup.py']:
    check('Original research producer: '+name,sha(PUB/'research/2026-11-23'/name)==sha(RESEARCH/'research/2026-11-23'/name))
check('Original public cross-dataset report',sha(PUB/'reports/public_five_20261123/metrics.csv')==sha(RESEARCH/'reports/public_five_20261123/metrics.csv'))
pred=rows(PUB/'app/assets/research/E1-S2-seed0/predictions.csv');by_id={int(r['nodeid']):r for r in pred}
for c in data['cases']:
    check('Case transactions #'+str(c['id']),not (Counter((e['s'],e['t'],e['value'],e['time']) for e in c['edges'])-expected))
    p=by_id[c['id']]
    check('Archived case scores #'+str(c['id']),math.isclose(c['gnn'],float(p['graphsage_score']),abs_tol=1e-7) and math.isclose(c['xgb'],float(p['xgboost_score']),abs_tol=1e-7) and c['truth']==int(p['isFraud']))
evaldata=read(SITE/'explore/lab/evaluation.json')
for setting,seeds in evaldata.items():
    for seed,d in seeds.items():
        run=PUB/f'app/assets/research/E1-{setting}-seed{seed}'
        exported=[[float(r[k]) for k in d['columns']] for r in rows(run/'predictions.csv')]
        check(f'E1 {setting} seed {seed} predictions',d['rows']==exported)
        check(f'E1 {setting} seed {seed} metrics',d['metrics']==read(run/'metrics.json')['models'])
follow=read(SITE/'explore/overview/followup.json')
for seed,d in enumerate(follow['runs']):check(f'Three-window seed {seed}',d==read(RESEARCH/f'experiments/research-extension-20261123/three-windows-seed{seed}/metrics.json'))
model=read(SITE/'explore/analyze/frozen.json')
for name,h in model['manifest']['files'].items():check('Frozen model source '+name,sha(RESEARCH/'models/inference-s2-seed0'/name)==h)
check('Research sample is exact raw CSV',sha(SITE/'explore/analyze/example-transactions.csv')==sha(raw/'transactions.csv'))
check('Research sample preserves inactive accounts',[int(r['nodeid']) for r in rows(SITE/'explore/analyze/research-nodes.csv')]==[int(r['nodeid']) for r in nodes])
public=rows(RESEARCH/'reports/public_five_20261123/metrics.csv')
report={'checked_on':'2026-12-11','checks_passed':len(checks),'transactions':len(tx),'accounts':len(nodes),'research_cases':len(data['cases']),'metric_rows':len(all_metrics),'sealed_evaluation_runs':10,'source_files':77,'checks':checks,'public_fixed_model_metrics':public,'versions':{'case_and_overview':'2026-11-16 E1 sealed evaluation','home_and_browser_model':'2026-11-23 S2 full seed0 fixed model','external':'See each report: fixed model reuse and Elliptic retraining are distinct experiments'}}
(SITE/'research-data-audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ['checks','public_fixed_model_metrics']},ensure_ascii=False,indent=2))
