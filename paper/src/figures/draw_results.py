from pathlib import Path
import numpy as np, csv
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.1,'pdf.fonttype':42,'axes.linewidth':.55})
folder=Path(__file__).resolve().parent
rows=list(csv.reader((folder/'main.csv').open(encoding='utf-8-sig')))[1:]
colors=['#58749A','#C46130','#007468']
labels=['Independent judges','After debate','CEMS']
f,axs=plt.subplots(1,2,figsize=(7.05,1.99))
f.subplots_adjust(left=.052,right=.996,top=.777,bottom=.128,wspace=.19)
for i,ax in enumerate(axs):
 x=np.arange(3)*1.15
 for n in range(3):
  vals=[float(rows[j*7+n+4][2+i*2]) for j in range(3)]
  rect=ax.bar(x+(n-1)*.32, vals, width=.294, color=colors[n],zorder=3)
  ax.bar_label(rect,fmt='%.3f',padding=1.4,fontsize=6.9,color='#1A252B')
 ax.set_title(['(a) COGMED   ·   MAE','(b) Wang   ·   MAE'][i],fontweight='bold',fontsize=8.5,pad=3)
 ax.set_xticks(x,['Qwen3-14B','Llama-8B','Mistral-7B'])
 ax.set_yticks(np.arange(0,6)*[.1,.2][i])
 ax.set_ylim(0,[.56,1.12][i])
 ax.set_xlim(-.575,2.875)
 ax.tick_params(length=0,pad=3)
 ax.spines[['top','right','left']].set_visible(False)
 ax.spines['bottom'].set_color('#758188')
 ax.grid(axis='y',linewidth=.5,color='#DBE2E4',zorder=0)
f.legend([Patch(color=c) for c in colors], labels,frameon=False,loc='upper center',ncol=3,bbox_to_anchor=(.5,1.025),handlelength=1.2,handletextpad=.55)
f.savefig(folder/'agent_mae.pdf',bbox_inches='tight',pad_inches=.03)

plt.close(f)
with (folder/'traits.csv').open(encoding='utf-8') as file:
 rows=list(csv.DictReader(file))
labels=['AutoSCORE','RULERS','BGE + Iso']
f,axs=plt.subplots(1,2,figsize=(7,2.33))
f.subplots_adjust(left=.116, right=.99, top=.79, bottom=.18,wspace=.47)
for j,(name,ax) in enumerate(zip(['cogmed','wang'],axs)):
 part=[r for r in rows if r['dataset']==name]
 y=np.arange(len(part))
 for n,label in enumerate(labels):
  d=[float(r['CEMS'])-float(r[label]) for r in part]
  ax.barh(y+.24*(n-1), d, height=.227, color=colors[n],zorder=3)
 ax.set_yticks(y,[r['trait'] for r in part],fontsize=7.5)
 ax.set_ylim(len(part)-.45,-.55)
 ax.set_xlim([-.098,-.20][j],0)
 ax.set_xticks(np.arange(-4,1)*[.02,.05][j])
 ax.tick_params(length=0,pad=3, labelsize=7.4)
 ax.spines[['top','bottom','left']].set_visible(False)
 ax.spines['right'].set_color('#758188')
 ax.grid(axis='x',linewidth=.55,color='#DBE2E4',zorder=0)
 ax.set_title(['(a) COGMED','(b) Wang'][j],fontweight='bold',fontsize=8.5,pad=3)
f.legend([Patch(color=c) for c in colors],labels,frameon=False,loc='upper center',ncol=3,bbox_to_anchor=(.53,1.015),handlelength=1.25)
f.text(.55,.015,'MAE difference (CEMS minus baseline)',ha='center',fontsize=8)
f.savefig(folder/'per_trait_delta_mae.pdf',bbox_inches='tight',pad_inches=.035)
