"""Report-width renderers for saved examples and attribution arrays."""
import re
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.font_manager import FontProperties
from PIL import Image

WIDTH = 6.4
INK = '#183047'
MUTED = '#526574'
CREDIT = 'Images © Amazon.com / ABO · CC BY 4.0'
CASES = {
    'agreement': 'Agreement',
    'text_rescues_image': 'Text rescues image',
    'image_rescues_text': 'Image rescues text',
    'fusion_failure_seating': 'Fusion error: chair',
    'fusion_failure_swatch': 'Fusion error: swatch',
}


def canvas(height):
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'pdf.fonttype': 42, 'ps.fonttype': 42}):
        return plt.figure(figsize=(WIDTH, height), dpi=150, facecolor='white')


def label(fig, x, y, text, size=8, **kwargs):
    return fig.text(x / WIDTH, 1 - y / fig.get_figheight(), text,
                    fontsize=size, color=kwargs.pop('color', INK), **kwargs)


def panel(fig, x, y, width, height):
    ax = fig.add_axes([x / WIDTH, 1 - (y + height) / fig.get_figheight(),
                       width / WIDTH, height / fig.get_figheight()])
    ax.axis('off')
    return ax


def rule(fig, y):
    fig.add_artist(plt.Line2D([.02, .98], [1-y/fig.get_figheight()]*2,
                             transform=fig.transFigure, color='#d8e1e7', lw=.6))


def save(fig, path):
    """Keep a fixed physical width and embed fonts in the companion PDF."""
    path = Path(path)
    with plt.rc_context({'pdf.fonttype': 42, 'ps.fonttype': 42}):
        fig.savefig(path.with_suffix('.png'), dpi=300)
        fig.savefig(path.with_suffix('.pdf'))
    plt.close(fig)


def wrap_label(fig, text, width, size, max_lines=4):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    font = FontProperties(family='DejaVu Sans', size=size)
    def fits(value):
        return renderer.get_text_width_height_descent(value, font, ismath=False)[0] / fig.dpi <= width
    lines = ['']
    for word in text.split():
        candidate = (lines[-1] + ' ' + word).strip()
        if fits(candidate):
            lines[-1] = candidate
        else:
            lines.append(word)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        while lines[-1] and not fits(lines[-1]+'…'):
            lines[-1] = lines[-1][:-1]
        lines[-1] += '…'
    return '\n'.join(lines)


def plot_training_pairs(records, root, path):
    height = .64 + .64 * len(records)
    fig = canvas(height)
    label(fig, .12, .23, 'Source Image', 9, weight='bold')
    label(fig, 1.30, .23, 'Original Title', 9, weight='bold')
    label(fig, 5.96, .23, 'Label', 9, ha='center', weight='bold')
    rule(fig, .36)
    for i, row in enumerate(records):
        y = .41 + .64*i
        ax = panel(fig, .12, y, .98, .43)
        with Image.open(Path(root) / 'images/original' / row['path']) as im:
            width, pixels_high = im.size
            ax.imshow(im.convert('RGB'))
        label(fig, .61, y+.56, f'{width} × {pixels_high} px', 7.2,
              ha='center', color=MUTED)
        label(fig, 1.30, y+.10, row['item_id'], 7.2, color=MUTED)
        title = wrap_label(fig, row['title'], 4.10, 8.5)
        label(fig, 1.30, y+.21, title, 8.5, va='top', linespacing=1.3)
        label(fig, 5.96, y+.32, row['label'].title(), 9,
              ha='center', weight='bold')
        rule(fig, y+.60)
    label(fig, WIDTH/2, height-.10, CREDIT, 6.8, ha='center', color=MUTED)
    save(fig, path)


def render_saved_figures(data_root, results, manifest, classes):
    """Render only the four report figures from original images and saved outputs."""
    from analysis import read_csv, interaction_examples
    from interpretability import render_saved_attributions
    rows = read_csv(manifest)
    results = Path(results)
    samples = [next(r for r in rows if r['label'] == c and r['split'] == 'train') for c in classes]
    plot_training_pairs(samples, data_root, results / 'eda_samples.png')
    interactions = read_csv(results / 'modality_interaction_cases.csv')
    test_rows = [r for r in rows if r['split'] == 'test']
    chosen = interaction_examples(test_rows, interactions, 'conflict')
    plot_conflict_pairs(chosen, interactions, data_root, results / 'modality_conflict.png')
    render_saved_attributions(results)


def plot_conflict_pairs(records, interactions, root, path):
    lookup = {r['item_id']: r for r in interactions}
    height = .64 + .53 * len(records)
    fig = canvas(height)
    centers = [3.78, 4.49, 5.20, 5.96]
    label(fig, .12, .22, 'Source image and title', 9, weight='bold')
    for x, heading in zip(centers, ['True', 'Image', 'Text', 'Fusion']):
        label(fig, x, .22, heading, 8.5, ha='center', weight='bold')
    rule(fig, .36)
    for i, row in enumerate(records):
        y = .41 + .53*i
        ax = panel(fig, .10, y, .76, .43)
        with Image.open(Path(root) / 'images/original' / row['path']) as im:
            ax.imshow(im.convert('RGB'))
        label(fig, .99, y+.10, row['item_id'], 7.2, color=MUTED)
        excerpt = textwrap.shorten(row['title'], width=103, placeholder='…')
        label(fig, .99, y+.20, '\n'.join(textwrap.wrap(excerpt, 34)),
              8, va='top', linespacing=1.3)
        v = lookup[row['item_id']]
        values = [v['true_label'], v['image_prediction'], v['text_prediction'], v['fusion_prediction']]
        for j, (x, value) in enumerate(zip(centers, values)):
            color = INK if j == 0 else '#176348' if value == v['true_label'] else '#a33531'
            label(fig, x, y+.29, value.title(), 8.7, ha='center', color=color,
                  weight='bold' if j == 3 else 'normal')
        rule(fig, y+.49)
    label(fig, WIDTH/2, height-.10, CREDIT, 6.8, ha='center', color=MUTED)
    save(fig, path)


def word_scores(title, offsets, attributions):
    words = []
    for match in re.finditer(r'\S+', title):
        indices = [i for i, (start, end) in enumerate(offsets)
                   if end > start and max(start, match.start()) < min(end, match.end())]
        if indices:
            words.append((match.group(), float(sum(attributions[i] for i in indices))))
    return words


def plot_gradcam(examples, maps, predictions, path):
    fig = canvas(6.25)
    cell = (WIDTH - .24) / len(examples)
    for i, row in enumerate(examples):
        center = .12 + (i+.5)*cell
        case = CASES.get(row['case'], row['case'].replace('_', ' '))
        label(fig, center, .16, f'({chr(97+i)}) ' + case.replace(': ', ':\n').replace(' rescues ', ' rescues\n'),
              7.7, ha='center', va='top', weight='bold', linespacing=1.15)
        label(fig, center, .59, row['item_id'], 6.6, ha='center', color=MUTED)
        label(fig, center, .76, f'True: {row["label"].title()}\nTarget: {row["target"].title()}',
              7.7, ha='center', va='top', linespacing=1.25)
    rule(fig, 1.02)
    for k, (kind, name) in enumerate([(None, 'Original Image'), ('image_only', 'Image-only Grad-CAM'), ('gated', 'Gated-fusion Grad-CAM')]):
        y = [1.14, 2.48, 4.10][k]
        label(fig, .12, y, name, 8.5, weight='bold')
        for i, row in enumerate(examples):
            x = .12 + i*cell
            ax = panel(fig, x+.035, y+.10, cell-.07, 1.02)
            ax.imshow(maps[row['item_id']+'__rgb'])
            if kind:
                cam = maps[row['item_id']+'__'+kind+'__cam']
                if cam.max() > 0:
                    ax.imshow(cam, cmap='jet', alpha=.42, vmin=0, vmax=1)
                p = predictions[kind][row['item_id']]
                label(fig, x+cell/2, y+1.27,
                      f'{p["pred_label"].title()} ({float(p["confidence"]):.3f})', 7.8, ha='center')
                label(fig, x+cell/2, y+1.42,
                      f'P(target) = {float(p["p_"+row["target"]]):.3f}', 7.2, ha='center', color=MUTED)
        if k < 2:
            rule(fig, y+(1.22 if k == 0 else 1.50))
    bar = fig.add_axes([.34, .070, .32, .012])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, 1), cmap='jet'), cax=bar, orientation='horizontal')
    cb.ax.tick_params(labelsize=6.5, length=2, pad=1)
    label(fig, WIDTH/2, 6.03, 'Positive target evidence · each map normalized independently', 6.8, ha='center')
    label(fig, WIDTH/2, 6.19, CREDIT+'; resized and annotated', 6.5, ha='center', color=MUTED)
    save(fig, path)


def plot_tokens(examples, tokens, predictions, path):
    # Measure words in physical units so wrapping is stable in PNG and PDF.
    probe = canvas(1)
    probe.canvas.draw()
    renderer = probe.canvas.get_renderer()
    font = FontProperties(family='DejaVu Sans', size=9)
    layouts = []
    for row in examples:
        paired = {}
        for kind in ['text_only', 'gated']:
            chosen = [t for t in tokens if t['item_id'] == row['item_id'] and t['model'] == kind]
            paired[kind] = word_scores(row['title'], [(int(t['start']), int(t['end'])) for t in chosen],
                                       [float(t['attribution']) for t in chosen])
        positions = []
        x, line = 0., 0
        for word, _ in paired['text_only']:
            width = renderer.get_text_width_height_descent(word, font, ismath=False)[0]/probe.dpi + .085
            if x+width > 4.82:
                x, line = 0., line+1
            positions.append((x, line))
            x += width
        layouts.append((row, paired, positions, line+1))
    plt.close(probe)
    heights = [.36 + 2*max(.29, count*.19+.03) for _, _, _, count in layouts]
    height = sum(heights) + .65
    fig = canvas(height)
    y = .14
    for i, ((row, paired, positions, count), block_height) in enumerate(zip(layouts, heights)):
        label(fig, .12, y,
              f'({chr(97+i)}) {CASES.get(row["case"], row["case"])} · {row["item_id"]}',
              8.5, weight='bold')
        label(fig, .12, y+.16, f'True: {row["label"].title()} · Shared target: {row["target"].title()}',
              7.6, color=MUTED)
        row_height = max(.29, count*.19+.03)
        for j, kind in enumerate(['text_only', 'gated']):
            row_y = y+.33+j*row_height
            p = predictions[kind][row['item_id']]
            label(fig, .12, row_y, 'Text only' if j == 0 else 'Gated fusion', 8.2, weight='bold')
            label(fig, .12, row_y+.14, f'{p["pred_label"].title()} ({float(p["confidence"]):.3f})', 7.4, color=MUTED)
            scale = max((abs(value) for _, value in paired[kind]), default=1) or 1
            for (word, value), (x, line) in zip(paired[kind], positions):
                normalized = value/scale
                label(fig, 1.43+x, row_y+line*.19, word, 9, va='center',
                      color='white' if abs(normalized) > .65 else '#132233',
                      bbox=dict(facecolor=plt.get_cmap('RdBu_r')(.5+.5*normalized),
                                edgecolor='none', boxstyle='round,pad=0.18'))
        y += block_height
        rule(fig, y-.13)
    bar = fig.add_axes([.31, .45/height, .38, .065/height])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(-1, 1), cmap='RdBu_r'), cax=bar, orientation='horizontal')
    cb.ax.tick_params(labelsize=6.5, length=2, pad=1)
    label(fig, WIDTH/2, height-.25, 'Signed target-logit contribution · blue negative / red positive · relative within each model',
          6.7, ha='center')
    label(fig, WIDTH/2, height-.08, 'Titles © Amazon.com / ABO · CC BY 4.0; highlighting and annotations added',
          6.5, ha='center', color=MUTED)
    save(fig, path)
