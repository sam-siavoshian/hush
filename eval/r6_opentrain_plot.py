"""Gain against hours of training video (numbers from eval/r6_opentrain_results.log). -> docs/research/r6_opentrain_hours.png"""
import os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
INK, SOFT, BLUE = '#191919', '#666666', '#257de0'
LOSS = [(.5, -.0960, -.1501, -.0442), (1, -.1408, -.1901, -.0948), (2, -.1549, -.2029, -.1064), (4.32, -.1591, -.2018, -.1160), (4.72, -.1736, -.2209, -.1271), (7.23, -.1711, -.2154, -.1275)]
OLD = [(.5, -2.0, -4.9, .7), (1, -2.3, -4.4, -.5), (2, -2.1, -4.1, -.1), (4.32, -2.9, -5.1, -.7)]; NEW = [(4.72, -3.7, -6.1, -1.4), (7.23, -3.0, -5.7, -.7)]


def draw(ax, pts, face, join=True):
    x, y, lo, hi = zip(*pts); ax.vlines(x, lo, hi, color=BLUE, lw=1.2, alpha=.55)
    if join: ax.plot(x, y, color=BLUE, lw=2)
    ax.plot(x, y, 'o', ms=8, mfc=face, mec=BLUE, mew=2, ls='none')


if __name__ == '__main__':
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK, 'axes.labelcolor': SOFT, 'xtick.color': SOFT, 'ytick.color': SOFT})
    f, (a, b) = plt.subplots(1, 2, figsize=(9.6, 4.1), dpi=200)
    draw(a, LOSS, BLUE); a.set_title('Loss per word piece', loc='left', fontsize=11); a.set_ylim(-.24, .02); a.annotate('4.7 h', (4.72, -.1736), (4.95, -.19), color=INK); a.annotate('7.2 h', (7.23, -.1711), (6.5, -.19), color=INK)
    draw(b, OLD, BLUE); draw(b, NEW, 'white'); b.set_title('Words wrong, percentage points', loc='left', fontsize=11); b.set_ylim(-6.8, 1.6)
    b.annotate('137 clips', (2, -2.1), (2.35, -1.6), color=INK, fontsize=9); b.annotate('129 of them,\nnewer word search', (7.23, -3), (5.0, -5.0), color=INK, fontsize=9)
    for x in (a, b):
        x.axhline(0, color=SOFT, lw=1); x.text(7.9, 0, 'untrained', ha='right', va='bottom', color=SOFT, fontsize=9); x.set_xlim(0, 8); x.set_xlabel('hours of webcam video trained on, main model only'); x.grid(axis='y', color='#e6e6e6', lw=.8); x.set_axisbelow(True)
        for s in ('top', 'right', 'left', 'bottom'): x.spines[s].set_visible(False)
        x.tick_params(length=0)
    f.suptitle('Most of the gain is there after one hour; past 4.7 hours nothing more is seen', x=.012, ha='left', fontsize=12.5, fontweight='bold')
    f.text(.012, .012, 'Change against the untrained model on held-out webcam clips; lower is better. Bars: 95% interval over talks. 1,800 clip passes at every size.', color=SOFT, fontsize=8.5)
    f.tight_layout(rect=(0, .035, 1, .97)); f.savefig(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs/research/r6_opentrain_hours.png'))
