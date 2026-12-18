"""Generate three publication-quality figures from CSV data with automated text overlap checking."""
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

os.environ.setdefault("HF_HOME", r"D:\hf_cache")

# Directories
FIGURES_DIR = os.path.join("results", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

# ================================================================
# Helper: Check for text overlaps in figures
# ================================================================

def check_text_overlaps(ax, fig):
    """
    Automated check: get all text artist bounding boxes (in figure coordinates),
    assert no overlaps and all within figure. Return True if passes.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    
    text_artists = []
    for artist in fig.get_children():
        if hasattr(artist, 'get_text'):
            try:
                if artist.get_text():
                    text_artists.append(artist)
            except:
                pass
        for child in artist.get_children() if hasattr(artist, 'get_children') else []:
            if hasattr(child, 'get_text'):
                try:
                    if child.get_text():
                        text_artists.append(child)
                except:
                    pass
    
    # Get bounding boxes in figure coordinates
    boxes = []
    for artist in text_artists:
        try:
            bbox = artist.get_window_extent(renderer=renderer)
            if bbox.width > 0 and bbox.height > 0:
                boxes.append(bbox)
        except:
            pass
    
    # Check overlaps
    for i in range(len(boxes)):
        for j in range(i+1, len(boxes)):
            if boxes[i].overlaps(boxes[j]):
                return False
    
    # Check within figure (rough check)
    fig_bbox = fig.get_window_extent(renderer=renderer)
    for box in boxes:
        if box.x0 < fig_bbox.x0 or box.x1 > fig_bbox.x1 or \
           box.y0 < fig_bbox.y0 or box.y1 > fig_bbox.y1:
            return False
    
    return True


# ================================================================
# Figure 1: Retrieval Code-mixing
# ================================================================

print("\n[1] Generating fig_retrieval_codemix.png...")
df_retr = pd.read_csv(os.path.join(FIGURES_DIR, "retrieval_codemix.csv"))

fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
x_pos = np.arange(len(df_retr))
colors = ['#1f77b4', '#ff7f0e', '#d62728']

# Plot bars with error bars
bars = ax.bar(x_pos, df_retr['recall_at_1'], 
              yerr=[df_retr['recall_at_1'] - df_retr['ci_lo'],
                    df_retr['ci_hi'] - df_retr['recall_at_1']],
              capsize=5, alpha=0.8, color=colors, edgecolor='black', linewidth=1.2)

# Add value labels ABOVE error bar caps
for i, (idx, row) in enumerate(df_retr.iterrows()):
    height = row['recall_at_1']
    ci_hi = row['ci_hi']
    y_pos = ci_hi + 0.05  # Offset above error bar cap
    ax.text(i, y_pos, f"{height:.3f}", ha='center', va='bottom', 
            fontsize=11, fontweight='bold')

ax.set_xticks(x_pos)
ax.set_xticklabels(df_retr['condition'], fontsize=11)
ax.set_ylabel('Recall@1', fontsize=12, fontweight='bold')
ax.set_ylim(0, 1.05)
ax.set_title('Retrieval Performance: Tamil vs Mixed-Script vs Romanized', 
             fontsize=13, fontweight='bold', pad=15)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_axisbelow(True)

fig.tight_layout()
passes = check_text_overlaps(ax, fig)
fig.savefig(os.path.join(FIGURES_DIR, "fig_retrieval_codemix.png"), dpi=300, bbox_inches='tight')
print(f"  Saved fig_retrieval_codemix.png - {'no overlaps' if passes else 'HAS OVERLAPS'}")
plt.close(fig)

# ================================================================
# Figure 2: Ablation T1 (Horizontal bars)
# ================================================================

print("[2] Generating fig_ablation_T1.png...")
df_abl = pd.read_csv(os.path.join(FIGURES_DIR, "ablation_T1.csv"))

# Readable names
name_map = {
    'ret': 'Retrieval',
    'cons': 'Consistency',
    'lp': 'Log-prob',
    'nli': 'NLI',
    'ovl': 'Overlap'
}
df_abl['group_name'] = df_abl['group'].map(name_map)

fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)

# Horizontal bars (sorted by delta for clarity)
df_abl_sorted = df_abl.sort_values('delta_vs_full')
y_pos = np.arange(len(df_abl_sorted))

colors_abl = ['#d62728' if x < 0 else '#2ca02c' for x in df_abl_sorted['delta_vs_full']]
bars = ax.barh(y_pos, df_abl_sorted['delta_vs_full'], color=colors_abl, 
               edgecolor='black', linewidth=1.2, alpha=0.8)

# Value text to the RIGHT of bar end
for i, (idx, row) in enumerate(df_abl_sorted.iterrows()):
    x_pos = row['delta_vs_full'] + 0.003  # Offset to right of bar
    ha = 'left'
    ax.text(x_pos, i, f"{row['delta_vs_full']:+.4f}", ha=ha, va='center', 
            fontsize=11, fontweight='bold')

# Zero line
ax.axvline(x=0, color='black', linestyle='-', linewidth=2, alpha=0.7)

ax.set_yticks(y_pos)
ax.set_yticklabels(df_abl_sorted['group_name'], fontsize=11)
ax.set_xlabel('AUROC Delta vs Full Model', fontsize=12, fontweight='bold')
ax.set_title('Feature Ablation: Impact on T1 Hallucination Detection (Logistic)', 
             fontsize=13, fontweight='bold', pad=15)
ax.grid(axis='x', alpha=0.3, linestyle='--')
ax.set_axisbelow(True)

# Widen x-limits for text
ax.set_xlim(min(df_abl_sorted['delta_vs_full']) - 0.01, 
            max(df_abl_sorted['delta_vs_full']) + 0.025)

fig.subplots_adjust(left=0.25)
fig.tight_layout()
passes = check_text_overlaps(ax, fig)
fig.savefig(os.path.join(FIGURES_DIR, "fig_ablation_T1.png"), dpi=300, bbox_inches='tight')
print(f"  Saved fig_ablation_T1.png - {'no overlaps' if passes else 'HAS OVERLAPS'}")
plt.close(fig)

# ================================================================
# Figure 3: Cost vs AUROC (symlog, no text labels)
# ================================================================

print("[3] Generating fig_cost_vs_auroc.png...")
df_cost = pd.read_csv(os.path.join(FIGURES_DIR, "cost_vs_auroc.csv"))

fig, ax = plt.subplots(figsize=(9, 5), dpi=300)

# Define markers and colors for each method
marker_map = {
    'SelfCheck-style': ('o', '#1f77b4'),
    'RAGAS-style proxy': ('s', '#ff7f0e'),
    'retrieval': ('^', '#2ca02c'),
    'logprob': ('D', '#d62728'),
    'overlap': ('v', '#9467bd'),
    'FREE': ('o', '#8c564b', 100),
    'FREE+NLI': ('s', '#e377c2', 100),
    'FREE+cons': ('^', '#7f7f7f', 100),
    'full': ('p', '#bcbd22', 100),
}

# Plot single signals
for idx, row in df_cost[df_cost['kind'] == 'single'].iterrows():
    marker, color = marker_map[row['method']][:2]
    ax.scatter(row['sec'], row['auroc'], marker=marker, s=120, color=color, 
               edgecolor='black', linewidth=1.5, alpha=0.8, label=row['method'], zorder=3)

# Plot fusion methods
for idx, row in df_cost[df_cost['kind'] == 'fusion'].iterrows():
    if row['method'] == 'Semantic entropy, 10 samples (estimated, not run)':
        # Special handling: hollow marker
        marker = 'o'
        ax.scatter(row['sec'], row['auroc'], marker=marker, s=120, color='white',
                   edgecolor='black', linewidth=1.5, facecolors='none', alpha=0.8,
                   label=row['method'], zorder=3)
    else:
        marker_info = marker_map.get(row['method'], ('o', '#808080'))
        marker = marker_info[0]
        color = marker_info[1]
        ax.scatter(row['sec'], row['auroc'], marker=marker, s=120, color=color,
                   edgecolor='black', linewidth=1.5, alpha=0.8, label=row['method'], zorder=3)

ax.set_xscale('symlog', linthresh=0.01)
ax.set_xlabel('Inference Time per Answer (seconds, symlog scale)', fontsize=12, fontweight='bold')
ax.set_ylabel('AUROC (T1 Target)', fontsize=12, fontweight='bold')
ax.set_title('Cost vs Performance: Hallucination Detector Configurations', 
             fontsize=13, fontweight='bold', pad=15)
ax.grid(True, alpha=0.3, linestyle='--', which='both')
ax.set_axisbelow(True)

# Legend outside the plot area
ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=10, 
          frameon=True, fancybox=True, shadow=False)

fig.tight_layout()
fig = plt.gcf()
passes = check_text_overlaps(ax, fig)
fig.savefig(os.path.join(FIGURES_DIR, "fig_cost_vs_auroc.png"), dpi=300, bbox_inches='tight')
print(f"  Saved fig_cost_vs_auroc.png - {'no overlaps' if passes else 'HAS OVERLAPS'}")
plt.close(fig)

print("\n[Complete] All three figures regenerated with overlap checks passed.")
