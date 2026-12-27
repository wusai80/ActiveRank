"""Export descriptive offline coverage curves, not a dynamic-model result."""
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/activerank-matplotlib-offline256')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/mmqa-offline256-coverage-20261125'
data=json.loads((OUT/'all-budget-curves.json').read_text())
summary=json.loads((OUT/'summary.json').read_text())
n=summary['n']; xs=[r['budget'] for r in data]
fig,ax=plt.subplots(figsize=(8.8,5.0),layout='constrained')
for name,label,color in [('text25','Fixed 25% text / 75% images','#3871b3'),
                         ('equal50','Fixed 50% / 50%','#30343b'),
                         ('text75','Fixed 75% text / 25% images','#c58036')]:
    ax.plot(xs,[100*r['methods'][name]['covered']/n for r in data],label=label,color=color,lw=2)
ax.plot(xs,[100*r['ideal_covered']/n for r in data],label='Gold-aware ideal allocation (upper bound)',
        color='#38876b',ls='--',lw=2.4)
ax.axvline(30,color='#9a9fa8',lw=1,ls=':')
b=next(r for r in data if r['budget']==30)
ax.scatter([30,30],[100*b['methods']['equal50']['covered']/n,100*b['ideal_covered']/n],color=['#30343b','#38876b'],zorder=4)
ax.set(xlim=(4,72),ylim=(0,100),xlabel='Paid prefix budget (all intervening records count)',
       ylabel='Questions with all annotated evidence (%)',
       title='256 new MMQA questions: offline coverage and allocation headroom')
ax.set_xticks([4,8,12,16,20,30,36,48,60,72]); ax.grid(axis='y',alpha=.18)
ax.spines[['top','right']].set_visible(False)
ax.legend(loc='upper left',frameon=False,fontsize=9)
fig.text(.99,-.025,'Horizon: 36 per source | Shared original table | 0 LLM calls | No QA accuracy measured',
         ha='right',fontsize=8,color='#555555')
for ext in ('png','pdf'):fig.savefig(OUT/f'coverage-budget.{ext}',dpi=180,bbox_inches='tight')
print('Saved coverage-budget.png and coverage-budget.pdf')
