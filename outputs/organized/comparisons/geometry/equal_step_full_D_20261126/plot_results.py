import csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent;d=json.loads((p/'results.json').read_text())
af=json.loads((p.parent/'equal_step_full_spectrum_20261126/results.json').read_text())
actual={r['model']:r for r in d['actual']};combined=[]
for row in d['results']:
 a=next(t for t in af['results'] if t['model']==row['model'] and t['r']==row['r'])
 combined.append(dict(**row,D64_mean=a['D64_mean'],A64_mean=a['A64_mean'],A_full_mean=a['full_nss_mean'],A_full_pooled=a['full_nss_pooled'],
                      actual_nss_pooled=a['actual_nss_pooled'],actual_mean_D_full_left_informative=actual[row['model']]['actual_mean_D_full_left_informative']))
with (p/'comparison.csv').open('w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(combined[0]));writer.writeheader();writer.writerows(combined)
fig,axes=plt.subplots(2,2,figsize=(14,9),sharex=True,constrained_layout=True)
colors=plt.get_cmap('tab10')
for column,step in enumerate([10,50]):
 arms=[m for m in d['manifest']['models'] if m['science_step']==step]
 for index,arm in enumerate(arms):
  rows=sorted([r for r in combined if r['model']==arm['id']],key=lambda r:r['r'])
  for ax,key in zip(axes[:,column],['mean_D_full_left_informative','A_full_mean']):
   ax.plot([r['r'] for r in rows],[r[key] for r in rows],marker='o',color=colors(index),label=f"{arm['label']} ({arm['id']}; M{arm['math_step']})")
 axes[0,column].set_title(f'Direction: Science{step} - Math boundary')
 axes[0,column].legend(fontsize=7.5)
 for row,label in enumerate(['Mean full-thin left D (q/gate/up: 108 matrices)','Mean full-spectrum A (all 252 matrices)']):
  ax=axes[row,column];ax.set_xscale('log');ax.set_yscale('log');ax.set_ylabel(label);ax.grid(True,which='both',alpha=.2)
 axes[1,column].set_xlabel('Shared per-matrix relative update length r')
fig.suptitle('Equal-step full-spectrum geometry\nD: informative tall-matrix column spaces; k/v/o/down left spaces are structurally fixed (D=0)')
fig.savefig(p/'full_geometry_curves.png',dpi=180);fig.savefig(p/'full_geometry_curves.pdf')
