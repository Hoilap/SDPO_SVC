import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent;d=json.loads((p/'results.json').read_text())
fig,axes=plt.subplots(2,2,figsize=(14,9),sharex=True,constrained_layout=True)
colors=plt.get_cmap('tab10')
for column,step in enumerate([10,50]):
 arms=[m for m in d['manifest']['models'] if m['science_step']==step]
 for index,arm in enumerate(arms):
  rows=sorted([r for r in d['results'] if r['model']==arm['id']],key=lambda r:r['r'])
  for ax,key in zip(axes[:,column],['D64_mean','full_nss_mean']):
   ax.plot([r['r'] for r in rows],[r[key] for r in rows],marker='o',color=colors(index),label=f"{arm['label']} ({arm['id']}; M{arm['math_step']})")
 axes[0,column].set_title(f'Direction from Science{step} - Math boundary')
 axes[0,column].legend(fontsize=7.5)
 for row,label in enumerate(['Mean D64 (retained Top-64 subspace metric)','Mean full-spectrum A = probe NSS']):
  ax=axes[row,column];ax.set_xscale('log');ax.set_yscale('log');ax.set_ylabel(label);ax.grid(True,which='both',alpha=.2)
 axes[1,column].set_xlabel('Shared per-matrix relative update length r')
fig.suptitle('Equal-step geometry: Top-64 subspace rotation and full-spectrum shift\nArithmetic means over 252 matrices; FP64 probes; each arm uses its own Math boundary')
fig.savefig(p/'full_spectrum_curves.png',dpi=180);fig.savefig(p/'full_spectrum_curves.pdf')
