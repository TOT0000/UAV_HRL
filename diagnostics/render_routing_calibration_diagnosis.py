"""Render the six actual HOL event timelines, without running the simulator."""
import argparse
import csv
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--timelines',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=list(csv.DictReader(args.timelines.open(encoding='utf-8-sig')))
    groups={}
    for row in rows:groups.setdefault(row['pair_id'],{})[row['variant']]=row
    assert len(groups)==6 and all(set(v)=={'reference','alternative'} for v in groups.values())
    fig,ax=plt.subplots(figsize=(10,4.9),layout='constrained')
    labels=[]
    for i,(identity,branches) in enumerate(sorted(groups.items())):
        labels.append(identity.replace('_m0050','').replace('_scene',' / scene '))
        for variant,offset,color in [('reference',-.17,'#2166ac'),('alternative',.17,'#df8f44')]:
            row=branches[variant];delay=float(row['GS_delay_ms'])
            ax.barh(i+offset,delay,height=.27,color=color,label=variant if i==0 else None)
            ax.text(delay+.12,i+offset,f'{delay:.3f} ms',va='center',fontsize=8,color=color)
            assert row['GS_timely']=='True' and float(row['age_seconds'])==0
    ax.axvline(15,color='#b2182b',ls='--',lw=1.5,label='FOV deadline: 15 ms')
    ax.set(yticks=range(len(labels)),yticklabels=labels,xlim=(0,16),
           xlabel='Actual GS completion after generation / decision (ms)',
           title='Six original HOL packets: different paths, all comfortably timely')
    ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True)
    ax.legend(loc='lower center',bbox_to_anchor=(.68,.01),frameon=False,fontsize=9)
    ax.spines[['top','right']].set_visible(False)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output_dir/'original_six_hol_timelines.png',dpi=180)
    fig.savefig(args.output_dir/'original_six_hol_timelines.svg')
    plt.close(fig)


if __name__=='__main__':main()
