"""Verify the four training stages and score each complete trio on validation."""
import os,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import cnn_sv35_front_scales_eval as ev, cnn_sv35_pool90 as run
from scripts import cnn_sv35_last90 as last

def main():
    ev.ev.KINDS=('floor',)
    ev.base_eval.COMPARE=[(n,'H60') for n in run.NAMES]+[(run.NAMES[1],run.NAMES[0])]
    ev.base_eval.COMPARE.append((last.NAME,'H60'))
    proof={}
    arms=['H60']
    for name in run.NAMES:
        if not all((ev.path(name,i,'budget')/'result.json').exists() for i in range(3)):
            continue
        arms.append(name)
        for seed in range(3):
            proof[name+str(seed)]=run.verify(name,seed)
            assert proof[name+str(seed)]
            for stage in ev.STAGES:
                cfg,ref=[ev.read(ev.path(n,seed,stage)/'config.json') for n in (name,'H60')]
                for field in ('events','protocol','steps','offset','total_views','stats','train_rows',
                              'precision','max_frames','end_lr','od_input','jitter','random_mirror',
                              'phase_ms','mirror_prob','sv','target','variant','arm','stage','seed',
                              'period_rule','sampling_arm','ln_half','sigma_ms','objective','warmup',
                              'plan','schedule','parameters','sources'):
                    assert cfg[field]==ref[field],(field,stage,name,seed)
                if stage=='warm':assert cfg['initial']==ref['initial']
    if all((ev.path(last.NAME,i,'budget')/'result.json').exists() for i in range(3)):
        for seed in range(3):
            proof[last.NAME+str(seed)]=last.verify(last.NAME,seed)
            assert proof[last.NAME+str(seed)]
        arms.append(last.NAME)
    if len(arms)==1:
        print('Waiting for a complete set of three seeds')
        return
    out=run.ROOT/'pool90'
    out.mkdir(exist_ok=True)
    frames=ev.ev.p4.ChartCache().frames
    for stage in ev.STAGES:
        selected=[a for a in arms if stage!='warm' or a!=last.NAME]
        if len(selected)<2:continue
        summary={mode:ev.evaluate(stage,selected,mode,frames) for mode in ('full','dan')}
        summary.update(proof=proof)
        (out/f'validation.{stage}.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':
    os.umask(0o077)
    main()
