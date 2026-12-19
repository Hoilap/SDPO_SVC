"""Publication/export plots of the measured equal-step spectral probes."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parent
data=json.loads((root/'results.json').read_text())
manifest=data['manifest']
fig,axes=plt.subplots(3,2,figsize=(14,12),sharex=True,layout='constrained')
colors=plt.get_cmap('tab10')
for col,step in enumerate([10,50]):
 arms=[m for m in manifest['models'] if m['science_step']==step]
 for index,arm in enumerate(arms):
  rows=sorted((r for r in data['results'] if r['model']==arm['id']),key=lambda r:r['r'])
  x=[r['r'] for r in rows]
  label=f"{arm['label']} ({arm['id']}; M{arm['math_step']})"
  for ax,key in zip(axes[:,col],['D_mean','A_mean','max_angle_deg_mean']):
   ax.plot(x,[r[key] for r in rows],marker='o',linewidth=1.5,color=colors(index),label=label)
 axes[0,col].set_title(f'Direction: Science step {step} - Math boundary')
 axes[-1,col].set_xlabel('Shared relative update length r (per matrix)')
 axes[0,col].legend(fontsize=7.5,loc='best')
 for row,label in enumerate(['Mean D64 (subspace rotation)','Mean A64 (top-spectrum change)','Mean maximum principal angle (degrees)']):
  ax=axes[row,col];ax.set_xscale('log');ax.set_yscale('log');ax.grid(True,which='both',alpha=.2);ax.set_ylabel(label)
fig.suptitle('Equal-step spectral geometry: Top-64 left singular subspaces\nArithmetic means over 252 projection matrices; FP64 probes; each arm uses its own Math boundary',fontsize=12)
fig.savefig(root/'equal_step_curves.png',dpi=180)
fig.savefig(root/'equal_step_curves.pdf')
