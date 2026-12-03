import csv
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
with (ROOT / 'analysis' / 'mechanism_figure.csv').open() as file:
    rows = list(csv.DictReader(file))

mpl.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 11,
    'axes.labelsize': 10, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.fontsize': 9, 'pdf.fonttype': 42,
})
red, blue, dark = '#a6403d', '#16706d', '#203246'
fig, axes = plt.subplots(2, 1, figsize=(7, 6.2), gridspec_kw={'height_ratios':[.93, 1.07]})
for ax in axes:
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=.20, linewidth=.7)
    ax.spines['left'].set_color('#a6afb9')
    ax.spines['bottom'].set_color('#a6afb9')

clearance = defaultdict(list)
releases = defaultdict(list)
for row in rows:
    point = (float(row['x']), float(row['y']), bool(int(row['contact_or_pass'])))
    (clearance if row['section'] == 'clearance' else releases)[row['case']].append(point)

ax = axes[0]
ax.set_title('(a) Added lift increases measured tube clearance', loc='left', weight='bold')
ax.axhline(0, color=dark, lw=1, ls='--')
ax.text(210, .8, 'Divider top', ha='right', va='bottom', color=dark)
for observations in clearance.values():
    x, y, contact = zip(*observations)
    ax.plot(x,y,color='#b6bfc7', lw=.85, zorder=1)
    for command, gap, hit in observations:
        ax.scatter(command, gap, color=red if hit else blue, marker='x' if hit else 'o', s=32, zorder=3)
ax.set(xlim=(185,212), ylim=(-7,19), xticks=[190,205], ylabel='Minimum tube clearance (mm)')
ax.set_xlabel('Commanded vertical lift (mm)')
ax.legend(handles=[Line2D([],[],marker='x',color=red,ls='',label='Divider contact'),
                   Line2D([],[],marker='o',color=blue,ls='',label='No divider contact')],
          loc='upper left', frameon=False)

ax=axes[1]
ax.set_title('(b) Opening gap and observed peak speed', loc='left', weight='bold')
x=np.linspace(0, 42, 300)
ax.plot(x, np.sqrt(2*9.81*x/1000), color='#8091a2', lw=1, ls=':', label='Ideal fall from rest')
ax.axhline(.30, color=dark, lw=1, ls='--')
ax.text(46, .318, '0.30 m/s acceptance limit', ha='right', color=dark)
for case, observations in releases.items():
    ax.plot(*[tuple(p[i] for p in observations) for i in (0, 1)],
            color=dark if case == '363-4' else '#b6bfc7', lw=1.35 if case == '363-4' else .85, zorder=2)
    for gap, speed, passed in observations:
        ax.scatter(gap, speed, color=blue if passed else red,
                   marker='D' if case == '363-4' else 'o', s=35 if case == '363-4' else 29, zorder=3)
ax.annotate('363, fixed command', xy=(13.65,.387), xytext=(17,.53), color=dark,
            arrowprops={'arrowstyle':'-', 'color':dark, 'lw':.7}, ha='left')
ax.set(xlim=(-3,48), ylim=(0,.95), ylabel='Peak speed after opening (m/s)')
ax.set_xlabel('Tube bottom above nominal seat at opening (mm)')
ax.legend(handles=[Line2D([],[],marker='o',color=blue,ls='',label='Placement passed'),
                   Line2D([],[],marker='o',color=red,ls='',label='Placement failed'),
                   Line2D([],[],color='#8091a2',ls=':',label='Ideal fall from rest')],
          loc='upper left', frameon=False)
fig.subplots_adjust(left=.14,right=.97,top=.93,bottom=.12,hspace=.62)
fig.savefig(ROOT / 'figures' / 'v7_physical_mechanism.pdf')
