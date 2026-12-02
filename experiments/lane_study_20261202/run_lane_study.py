import os,sys,shutil,json,subprocess,hashlib,time,csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
SRC=Path(__file__).resolve().parents[2]
OUT=SRC/'experiments'/'lane_study_20261202'
CODE=OUT/'source'
LOGS=OUT/'logs'
PY=Path(sys.executable)
def run(module,args,log):
    env=os.environ.copy(); env['PYTHONIOENCODING']='utf-8'; env['PYTHONDONTWRITEBYTECODE']='1'
    bootstrap="import sys,os,runpy; import sumo,torch; os.environ['SUMO_HOME']=sumo.SUMO_HOME; torch.set_num_threads(1); m=sys.argv.pop(1); runpy.run_module(m,run_name='__main__')"
    for attempt in range(3):
        logfile=LOGS/(log if attempt==0 else log+f'.retry{attempt}')
        if logfile.exists(): logfile=logfile.with_name(logfile.name+f'.{time.time_ns()}')
        with logfile.open('w',encoding='utf-8') as f:
            p=subprocess.run([str(PY),'-u','-c',bootstrap,module,*args],cwd=CODE,env=env,stdout=f,stderr=subprocess.STDOUT)
        if not p.returncode: break
        if 'Address already in use' not in logfile.read_text(encoding='utf-8'): raise RuntimeError(str(logfile))
        time.sleep(2+attempt)
    if p.returncode: raise RuntimeError(log)
    print('DONE',log,flush=True)
def job(algo):
    for seed in [42,43,44]:
        mod='training.train_q_learning' if algo=='q_learning' else 'training.train_dqn'
        extra=[] if algo=='q_learning' else ['--algorithm',algo]
        trainlog=CODE/'results'/f'{algo}_lane'/f'seed_{seed}'/'training_log.csv'
        trained=trainlog.exists() and len(list(csv.DictReader(trainlog.open(encoding='utf-8-sig'))))==200
        if not trained: run(mod,extra+['--seed',str(seed),'--episodes','200','--lane-change','--density','mixed','--routes','straight','left','right'],f'{algo}_{seed}_train.log')
        mod='evaluation.evaluate_q_learning' if algo=='q_learning' else 'evaluation.evaluate_dqn'
        testlog=OUT/'testing'/algo/f'seed_{seed}'/'evaluation_episodes.csv'
        tested=testlog.exists() and len(list(csv.DictReader(testlog.open(encoding='utf-8-sig'))))==180
        if not tested: run(mod,extra+['--train-seed',str(seed),'--lane-change','--density','all','--route','all','--episodes','20','--seed','1000','--output-dir',str(OUT/'testing'/algo/f'seed_{seed}')],f'{algo}_{seed}_test.log')
        dest=OUT/'training'/algo/f'seed_{seed}'; dest.mkdir(parents=True,exist_ok=True)
        target=dest/'training_log.csv'
        if not target.exists():
            shutil.copy2(CODE/'results'/f'{algo}_lane'/f'seed_{seed}'/'training_log.csv',target)
def main():
    if (OUT/'COMPLETE').exists():
        raise SystemExit('Archived run is complete. Use a new OUT directory for another study.')
    OUT.mkdir(parents=True,exist_ok=True); LOGS.mkdir(exist_ok=True)
    if CODE.exists():
        for algo in ['q_learning','dqn','double_dqn']: job(algo)
        run('evaluation.evaluate_rule_based',['--lane-change','--density','all','--route','all','--episodes','20','--seed','1000','--output-dir',str(OUT/'testing'/'rule_based')],'rule_based_test.log')
        (OUT/'COMPLETE').write_text('All training and evaluation commands succeeded.')
        return
    CODE.mkdir()
    for name in ['algorithms','baseline','environment','evaluation','training']:
        shutil.copytree(SRC/name,CODE/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    hashes={str(p.relative_to(CODE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in CODE.rglob('*') if p.is_file()}
    (OUT/'config.json').write_text(json.dumps(dict(episodes=200,seeds=[42,43,44],test_seed=1000,test_episodes_per_density_route=20,max_steps=300,lane_change=True,source_sha256=hashes),indent=2),encoding='utf-8')
    for algo in ['q_learning','dqn','double_dqn']: job(algo)
    run('evaluation.evaluate_rule_based',['--lane-change','--density','all','--route','all','--episodes','20','--seed','1000','--output-dir',str(OUT/'testing'/'rule_based')],'rule_based_test.log')
    (OUT/'COMPLETE').write_text('All training and evaluation commands succeeded.')
if __name__=='__main__': main()
