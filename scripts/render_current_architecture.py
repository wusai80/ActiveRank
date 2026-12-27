"""Editable vector architecture of the frozen, single-feedback ActiveRank method."""
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/activerank-architecture-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/architecture-current-20261127'
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none',
                     'font.size': 12, 'axes.unicode_minus': False})
fig, ax = plt.subplots(figsize=(20, 10.6))
fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
ax.set(xlim=(0, 20), ylim=(0, 10.6)); ax.axis('off')
INK = '#172B42'; MUTED = '#536779'; LINE = '#C9D5DF'
BLUE = '#345CC9'; BLUE_BG = '#EEF3FF'
TEAL = '#087C76'; TEAL_BG = '#EAF7F3'
GOLD = '#9D6318'; GOLD_BG = '#FFF5E5'


def text(x, y, s, size=12, color=INK, weight='normal', ha='left', va='top', **kw):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight=weight,
                   ha=ha, va=va, linespacing=1.45, **kw)


def box(x, y, w, h, face='white', edge=LINE, lw=1.2, dash=False, radius=.13):
    patch = FancyBboxPatch((x, y), w, h,
        boxstyle=f'round,pad=0,rounding_size={radius}', linewidth=lw,
        facecolor=face, edgecolor=edge, linestyle=(0, (4, 3)) if dash else 'solid')
    ax.add_patch(patch)
    return patch


def arrow(start, end, color=MUTED, dash=False, rad=0, lw=1.5):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=14,
        linewidth=lw, color=color, linestyle=(0, (4, 3)) if dash else 'solid',
        connectionstyle=f'arc3,rad={rad}'))


def stage(x, w, n, title, subtitle, color):
    box(x, 4.7, w, 4.45)
    box(x+.16, 8.56, .37, .37, face=color, edge=color, radius=.09)
    text(x+.345, 8.745, str(n), size=12, color='white', weight='bold', ha='center', va='center')
    text(x+.66, 8.91, title, size=14.5, weight='bold')
    text(x+.19, 8.35, subtitle, size=10.3, color=MUTED)


text(.45, 10.23, 'ActiveRank: evidence-guided source budgets + selective jumping', size=25, weight='bold')
text(.48, 9.78, 'Current frozen architecture  |  Text + image queues, shared table context, one aggregate-feedback checkpoint',
     size=13, color=MUTED)

xs = [.45, 4.0, 7.78, 11.72, 15.8]
ws = [3.17, 3.4, 3.56, 3.7, 3.75]
stage(xs[0], ws[0], 1, 'Ranked sources', 'Conventional retrieval', MUTED)
stage(xs[1], ws[1], 2, 'Initial reasoning', 'Same LLM · two initial calls', BLUE)
stage(xs[2], ws[2], 3, 'Local controller', 'Frozen rules · no task-specific training', TEAL)
stage(xs[3], ws[3], 4, 'One feedback', 'Same LLM · at most one extra call', BLUE)
stage(xs[4], ws[4], 5, 'Final selection', 'Deterministic continuation', TEAL)
for i in range(4):
    arrow((xs[i]+ws[i]+.035, 6.89), (xs[i+1]-.035, 6.89))
# The full candidate pool bypasses initial LLM inspection.
ax.plot([2.035, 2.035, 9.56], [9.16, 9.42, 9.42], color=TEAL, lw=1.1, linestyle=(0,(4,3)))
arrow((9.56, 9.42), (9.56, 9.16), color=TEAL, dash=True, lw=1.1)
text(5.8, 9.43, 'Full H36 pool + cheap local features (no full-pool LLM read)', size=9.9,
     color=TEAL, ha='center', va='center', bbox=dict(facecolor='white', edgecolor='none', pad=2))

# 1: unimodal rankers remain conventional and separate.
box(.65, 7.56, 2.77, .48, face='#F3F6FA')
text(2.035, 7.8, 'Question q + shared table', size=11.6, weight='bold', ha='center', va='center')
for y, title, color in [(6.92, 'Text queue · BM25', TEAL), (5.87, 'Image queue · CLIP', BLUE)]:
    text(.68, y, title, size=12.3, weight='bold', color=color)
    for j in range(6):
        box(.7+j*.365, y-.65, .285, .34, face=(TEAL_BG if color==TEAL else BLUE_BG), edge=color, lw=.7, radius=.04)
        text(.842+j*.365, y-.48, str(j+1), size=9, ha='center', va='center', color=color)
    text(3.0, y-.48, '…', size=16, ha='center', va='center', color=MUTED)
text(.68, 5.05, 'H = 36 candidates per source', size=10.6, color=MUTED)

# 2: requirements and parameters, rather than direct full-pool LLM reranking.
box(4.2, 7.15, 3.0, .89, face=BLUE_BG, edge='#BDCBEF')
text(4.37, 7.88, 'LLM 1 · evidence needs', size=12.1, weight='bold', color=BLUE)
text(4.37, 7.51, 'Question + 2 text + 2 images', size=11.0)
arrow((5.7, 7.12), (5.7, 6.91), color=BLUE)
box(4.2, 5.87, 3.0, 1.0, face=BLUE_BG, edge='#BDCBEF')
text(4.37, 6.7, 'LLM 2 · source parameters', size=11.8, weight='bold', color=BLUE)
text(4.37, 6.34, 'Needs + same initial evidence\n+ first 12 titles per source', size=10.7)
text(4.24, 5.56, 'Output: needs, source importance,\nentity hypotheses and parameters θ', size=10.6, color=MUTED)

# 3: cheap screening and an untrained head use the initial LLM outputs.
box(7.98, 6.82, 3.16, 1.22, face=TEAL_BG, edge='#ABD7CE')
text(8.15, 7.89, 'Cheap evidence screening', size=12.1, weight='bold', color=TEAL)
text(8.15, 7.53, 'Text: need match + repetition\nImages: duplicate / similarity cues\nProtect the initial 2 + 2 records', size=10.6)
text(8.15, 6.58, 'Local quota allocator', size=12.1, weight='bold', color=TEAL)
text(8.15, 6.23, 'Needs + θ → initial quotas (k⁰T, k⁰I)', size=10.9)
arrow((9.56, 5.99), (9.56, 5.77), color=TEAL)
box(7.98, 4.99, 3.16, .75, face=GOLD_BG, edge='#E1C99F')
text(9.56, 5.57, 'Acquire checkpoint E₈', size=12.1, weight='bold', ha='center', color=GOLD)
text(9.56, 5.24, 'Initial quotas + cheap-cue jumping', size=10.1, ha='center')

# 4: a single genuine multimodal observation and sparse decision response.
box(11.92, 6.72, 3.3, 1.32, face=BLUE_BG, edge='#BDCBEF')
text(12.09, 7.88, 'LLM 3 · aggregate evidence', size=12.0, weight='bold', color=BLUE)
text(12.09, 7.51, 'Inspect 8 paid records + table\nBuild cited facts and unresolved needs\nCompare with remaining H36 metadata', size=10.6)
text(12.0, 6.45, 'Return three coupled decisions', size=11.6, weight='bold')
text(12.02, 6.02, 'ΔkT, ΔkI   Additional source quotas\nπ             Prioritize / neutral / defer\nstop        Only if evidence is sufficient', size=10.8)
text(12.02, 4.98, 'No unseen content treated as known facts', size=9.7, color=MUTED)

# 5: ordinal decisions and fixed features determine which records to select.
box(16.0, 6.55, 3.35, 1.49, face=TEAL_BG, edge='#ABD7CE')
text(16.17, 7.88, 'Budgeted jump selector', size=12.1, weight='bold', color=TEAL)
text(16.17, 7.51, 'Keep the paid checkpoint\nApply revised source quotas\nPriority buckets → frozen cheap cues\nDeferred candidates stay available', size=10.7)
arrow((17.675, 6.51), (17.675, 6.23), color=TEAL)
box(16.0, 5.2, 3.35, .98, face=GOLD_BG, edge='#E1C99F')
text(17.675, 5.97, 'Final evidence context C', size=13, weight='bold', color=GOLD, ha='center')
text(17.675, 5.55, '|C| ≤ B = 30 records', size=13.5, ha='center', weight='bold')

# Small initial plans bypass the feedback checkpoint, matching frozen execution.
ax.plot([9.56, 9.56, 17.675], [4.7, 4.37, 4.37], color=MUTED, lw=1.1, linestyle=(0,(4,3)))
arrow((17.675, 4.37), (17.675, 4.69), dash=True, lw=1.1)
text(13.63, 4.32, 'Initial plan below 8 records: return that plan; omit feedback', size=10.3,
     color=MUTED, ha='center', va='top', bbox=dict(facecolor='white', edgecolor='none', pad=1.5))

# Explanatory lower band: distinguish the two decisions central to the method.
box(.45, 1.1, 11.55, 2.67, face='#F8FAFC', edge='#D8E0E8')
text(.72, 3.51, 'The core idea: decide both HOW MANY and WHICH records to take', size=15, weight='bold')
text(.76, 2.91, 'SOURCE BUDGETS', size=10, color=BLUE, weight='bold')
text(.76, 2.55, '(k⁰T, k⁰I) → (k¹T, k¹I)', size=18, weight='bold', color=BLUE)
text(.76, 1.97, 'Question-specific allocation, revised\nafter observing complementary evidence.', size=11.3)
ax.plot([5.35,5.35],[1.43,2.98],color=LINE,lw=1)
text(5.67, 2.91, 'WITHIN-SOURCE SELECTION', size=10, color=TEAL, weight='bold')
text(5.67, 2.55, 'Prefix → selective jumps', size=18, weight='bold', color=TEAL)
text(5.67, 1.97, 'Fill unresolved needs; defer low-value candidates.\nPreserve all already-paid evidence.', size=11.3)

box(12.3, 1.1, 7.25, 2.67, face='white', edge=LINE)
text(12.57, 3.51, 'Budget and scope', size=15, weight='bold')
text(12.57, 3.02, 'B30 final context · H36/source · 8-record checkpoint\nAt most 2 initial LLM calls + 1 feedback call per query\nOffline matching and metadata tokens have separate costs', size=11.1)
box(12.57, 1.37, 6.71, .48, face='#FAFBFC', dash=True)
text(15.925, 1.61, 'Downstream answer reader: not run in the current coverage study', size=10.4,
     color=MUTED, ha='center', va='center')

text(.48, .69, 'Evaluation: seal all selections, then score annotated evidence coverage. Coverage is not answer accuracy.', size=11.2, color=MUTED)
text(.48, .33, 'Implementation note: the legacy initial parameter prompt uses B12; the unchanged local allocator rebases its parameters to B30.',
     size=9.9, color=MUTED)

fig.savefig(OUT/'architecture.svg', format='svg', facecolor='white')
fig.savefig(OUT/'architecture.png', dpi=180, facecolor='white')
print(OUT/'architecture.svg')
print(OUT/'architecture.png')
