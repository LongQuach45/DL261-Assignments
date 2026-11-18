"""Official ABO preparation, family-aware splits, integrity audit and feature caching."""
import collections
import csv
import gzip
import io
import json
import time
import threading
import unicodedata
import importlib.metadata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import imagehash
import numpy as np
import torch
from PIL import Image, ImageOps, ImageDraw, ImageFont
from sklearn.model_selection import StratifiedGroupKFold
from torchvision.transforms import functional as TF
from torch.utils.data import Dataset, DataLoader

from utils import digest, file_hash, save_json, write_csv, synchronize

BASE = 'https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/'
_DOWNLOAD_LOCKS = collections.defaultdict(threading.Lock)


def normalize(value):
    return ' '.join(unicodedata.normalize('NFKC', str(value)).casefold().split())


def retrieve(key, root, retries=3):
    with _DOWNLOAD_LOCKS[str(Path(root) / key)]:
        return _retrieve_unlocked(key, root, retries)


def _retrieve_unlocked(key, root, retries=3):
    path = Path(root) / key
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            with urlopen(BASE + key, timeout=90) as response:
                payload = response.read()
            temp = path.with_suffix(path.suffix + '.part')
            temp.write_bytes(payload)
            temp.replace(path)
            return path
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def canonicalize(records):
    items = collections.defaultdict(list)
    for record in records:
        items[record['item_id']].append(record)
    kept, exclusions = [], []
    for item_id, group in items.items():
        if len({r['label'] for r in group}) > 1:
            exclusions.append(dict(item_id=item_id, reason='conflicting marketplace labels'))
        else:
            kept.append(min(group, key=lambda r: (r['domain'] != 'amazon.com', r['domain'])))
    return sorted(kept, key=lambda r: r['item_id']), exclusions


def family_groups(rows, extra_edges=()):
    parents = list(range(len(rows)))
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    seen = {}
    for i, r in enumerate(rows):
        keys = [('image', v) for v in r['images']] + [('title', normalize(r['title']))]
        brand = normalize(r['brand'])
        for value in r['model_values']:
            value = normalize(value)
            if brand and len(value) >= 3 and value not in {brand, 'unknown', 'generic', 'none', 'n/a', 'na', 'default', '0', '000'}:
                keys.append(('model', brand, value))
        for key in keys:
            if key in seen:
                parents[root(i)] = root(seen[key])
            else:
                seen[key] = i
    positions = {r['item_id']: i for i, r in enumerate(rows)}
    for left, right in extra_edges:
        if left in positions and right in positions:
            parents[root(positions[left])] = root(positions[right])
    groups = collections.defaultdict(list)
    for i, record in enumerate(rows):
        groups[root(i)].append(record)
    return list(groups.values())


def select_split(groups, config):
    groups = [g for g in groups if len({r['label'] for r in g}) == 1]
    for group in groups:
        group_id = digest('|'.join(sorted(r['item_id'] for r in group)))
        for r in group:
            r['group_id'] = group_id
    selected = [r for g in groups if g[0]['label'] != 'GROCERY' for r in g]
    count = 0
    grocery = sorted((g for g in groups if g[0]['label'] == 'GROCERY'), key=lambda g: digest('42|' + g[0]['group_id']))
    for group in grocery:
        if count + len(group) <= config['grocery_cap']:
            selected.extend(group)
            count += len(group)
    selected.sort(key=lambda r: r['item_id'])
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=config['split_seed'])
    for fold, (_, ids) in enumerate(splitter.split(np.zeros(len(selected)), [r['label'] for r in selected], [r['group_id'] for r in selected])):
        for i in ids:
            selected[i]['fold'] = fold
            selected[i]['split'] = 'test' if fold == 0 else ('validation' if fold == 1 else 'train')
    validate_manifest(selected, config['classes'])
    return selected


def validate_manifest(rows, classes, minimum=5000):
    assert len(rows) >= minimum, 'Dataset fell below the approved scope; review required'
    assert len({r['item_id'] for r in rows}) == len(rows)
    groups = collections.defaultdict(set)
    for r in rows:
        groups[r['group_id']].add(r['split'])
    assert all(len(v) == 1 for v in groups.values()), 'Family leakage'
    for split in ('train', 'validation', 'test'):
        assert {r['label'] for r in rows if r['split'] == split} == set(classes), (split, 'missing class')


def metadata(config, root):
    def shard(suffix):
        key = f'listings/metadata/listings_{suffix}.json.gz'
        path = retrieve(key, root)
        result = []
        for line in gzip.decompress(path.read_bytes()).splitlines():
            d = json.loads(line)
            title = next((str(x['value']).strip() for x in d.get('item_name', []) if x.get('language_tag') == 'en_US' and str(x.get('value', '')).strip()), '')
            labels = d.get('product_type', [])
            labels = [labels] if isinstance(labels, str) else [x['value'] for x in labels if x.get('value')]
            if title and d.get('main_image_id') and len(set(labels)) == 1:
                result.append(dict(item_id=d['item_id'], domain=d['domain_name'], label=labels[0], title=title,
                    image=d['main_image_id'], images=[d['main_image_id'], *d.get('other_image_id', [])],
                    brand=next((str(x['value']) for x in d.get('brand', []) if x.get('language_tag') == 'en_US'), ''),
                    model_values=[str(x['value']) for key in ('model_name', 'model_number') for x in d.get(key, []) if x.get('value')]))
        return result, dict(url=BASE + key, sha256=file_hash(path))
    with ThreadPoolExecutor(max_workers=4) as pool:
        parts = list(pool.map(shard, '0123456789abcdef'))
    rows, exclusions = canonicalize([r for records, _ in parts for r in records])
    path = retrieve('images/metadata/images.csv.gz', root)
    images = {r['image_id']: r for r in csv.DictReader(io.StringIO(gzip.decompress(path.read_bytes()).decode()))}
    rows = [r for r in rows if r['label'] in config['classes']]
    for r in rows:
        if r['image'] not in images:
            exclusions.append(dict(item_id=r['item_id'], reason='missing main-image metadata'))
        else:
            r['path'] = images[r['image']]['path']
    inventory = [p[1] for p in parts] + [dict(url=BASE + 'images/metadata/images.csv.gz', sha256=file_hash(path))]
    return [r for r in rows if 'path' in r], exclusions, inventory


def prepare(config, root, manifests):
    root, manifests = Path(root), Path(manifests)
    rows, exclusions, inventory = metadata(config, root)
    print(f'Auditing {len(rows)} candidate main images', flush=True)
    # Audit all five-class candidates before selection so duplicates cannot cross the cap boundary.
    def inspect(r):
        try:
            path = retrieve('images/original/' + r['path'], root)
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                rgb = ImageOps.exif_transpose(im).convert('RGB')
                return dict(item_id=r['item_id'], sha256=file_hash(path), pixel_sha256=digest(rgb.tobytes() + str(rgb.size).encode()),
                    phash=str(imagehash.phash(rgb)), width=rgb.width, height=rgb.height, format=im.format, bytes=path.stat().st_size)
        except Exception as error:
            return dict(item_id=r['item_id'], error=f'{type(error).__name__}: {error}')
    with ThreadPoolExecutor(max_workers=32) as pool:
        audit = []
        for info in pool.map(inspect, rows):
            audit.append(info)
            if len(audit) % 200 == 0:
                print(f'Audited {len(audit)}/{len(rows)} images', flush=True)
    valid = {r['item_id']: r for r in audit if 'error' not in r}
    exclusions += [dict(item_id=r['item_id'], reason=r['error']) for r in audit if 'error' in r]
    rows = [r for r in rows if r['item_id'] in valid]
    edges, duplicates = [], []
    by_hash = {}
    hashes = []
    for r in rows:
        info = valid[r['item_id']]
        for key in ('sha256', 'pixel_sha256'):
            value = key + info[key]
            if value in by_hash:
                edges.append((r['item_id'], by_hash[value]))
                duplicates.append(dict(left=r['item_id'], right=by_hash[value], kind=key, distance=0))
            else:
                by_hash[value] = r['item_id']
        hashes.append(int(info['phash'], 16))
    # Conservative pre-split grouping of every pHash distance <=4, including false positives.
    # This avoids subjective test-informed duplicate decisions; candidate sheets expose over-grouping.
    for i, r in enumerate(rows):
        for j in range(i):
            distance = (hashes[i] ^ hashes[j]).bit_count()
            if distance <= 4:
                edges.append((r['item_id'], rows[j]['item_id']))
                duplicates.append(dict(left=r['item_id'], right=rows[j]['item_id'], kind='phash_candidate_grouped', distance=distance))
    groups = family_groups(rows, edges)
    mixed = [g for g in groups if len({r['label'] for r in g}) > 1]
    exclusions += [dict(item_id=r['item_id'], reason='mixed-category family/duplicate component') for g in mixed for r in g]
    selected = select_split(groups, config)
    for r in selected:
        r.update({k: valid[r['item_id']][k] for k in ('sha256', 'pixel_sha256', 'phash', 'width', 'height', 'format', 'bytes')})
    fields = ['item_id', 'domain', 'label', 'image', 'path', 'group_id', 'fold', 'split', 'title', 'sha256', 'pixel_sha256', 'phash', 'width', 'height', 'format', 'bytes']
    write_csv(manifests / 'split_manifest.csv', selected, fields)
    write_csv(manifests / 'excluded_records.csv', exclusions, ['item_id', 'reason'])
    write_csv(manifests / 'perceptual_duplicates.csv', duplicates, ['left', 'right', 'kind', 'distance'])
    write_csv(manifests / 'media_audit.csv', audit, ['item_id', 'sha256', 'pixel_sha256', 'phash', 'width', 'height', 'format', 'bytes', 'error'])
    review = [p for p in duplicates if p['kind'] == 'phash_candidate_grouped' and valid[p['left']]['pixel_sha256'] != valid[p['right']]['pixel_sha256']][:8]
    if review:
        canvas = Image.new('RGB', (1000, 260 * len(review) + 70), 'white')
        draw = ImageDraw.Draw(canvas)
        font_path = '/System/Library/Fonts/Supplemental/Arial.ttf'
        font = ImageFont.truetype(font_path, 15) if Path(font_path).exists() else ImageFont.load_default(size=15)
        lookup = {r['item_id']: r for r in rows}
        import textwrap
        for index, pair in enumerate(review):
            for column, key in enumerate(['left', 'right']):
                record = lookup[pair[key]]
                with Image.open(root / 'images/original' / record['path']) as image:
                    image = ImageOps.contain(image.convert('RGB'), (230, 205))
                    canvas.paste(image, (column * 500, index * 260))
                label = f'{record["item_id"]} / {record["label"]}\npHash distance: {pair["distance"]}\n' + '\n'.join(textwrap.wrap(record['title'], 28)[:7])
                draw.text((column * 500 + 240, index * 260 + 5), label, font=font, fill='black')
        draw.text((15, len(review) * 260 + 10), 'Conservatively grouped candidates, not verified duplicates. Images © Amazon.com / ABO / CC BY 4.0.', font=font, fill='black')
        canvas.save(manifests / 'duplicate_review.jpg', quality=90)
    save_json(manifests / 'reproducibility_metadata.json', dict(source_inventory=inventory, config=config,
        manifest_sha256=file_hash(manifests / 'split_manifest.csv'), candidate_pairs=len(audit), valid_candidates=len(valid),
        selected_pairs=len(selected), mixed_groups=len(mixed), duplicate_policy='Conservatively group pHash distance <=4; mixed labels excluded',
        selection_revision='Media-validated before experiments; proposal counts are preliminary'))
    return selected


def load_manifest(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream))


def restore_media(rows, root):
    """Populate a clean clone's media cache without changing its frozen split."""
    def restore(r):
        path = retrieve('images/original/' + r['path'], root)
        if file_hash(path) != r['sha256']:
            raise ValueError(f'Source image changed: {r["item_id"]}; preserve manifest and review source revision')
    # Shared image IDs need only one download, avoiding concurrent writes to the same cache key.
    unique = {r['path']: r for r in rows}
    with ThreadPoolExecutor(max_workers=32) as pool:
        list(pool.map(restore, unique.values()))


def image_tensor(path, size=224):
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert('RGB')
        rgb = ImageOps.pad(rgb, (size, size), method=Image.Resampling.BILINEAR, color='white')
        return TF.normalize(TF.to_tensor(rgb), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


class PairedDataset(Dataset):
    def __init__(self, rows, root, size=224):
        self.rows, self.root, self.size = rows, Path(root), size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return image_tensor(self.root / 'images/original' / row['path'], self.size), row['title'], row['item_id']


def feature_key(rows, config):
    return digest(json.dumps(dict(records=[(r['item_id'], r['sha256'], r['title'], r['split']) for r in rows],
        image_weights=config['image_weights'], text_model=config['text_model'], text_revision=config['text_revision'],
        image_size=config['image_size'], max_tokens=config['max_tokens'], preprocessing='RGB_EXIF_pad_bilinear_white_ImageNet_v1',
        dependencies={name: importlib.metadata.version(name) for name in ['torch', 'torchvision', 'transformers', 'Pillow']}), sort_keys=True))


def extract(rows, config, root, cache, encoders, device):
    key = feature_key(rows, config)
    path = Path(cache) / f'{key}.pt'
    if path.exists():
        return torch.load(path, map_location='cpu', weights_only=True)
    encoders.to(device).eval()
    images, texts, lengths = [], [], []
    synchronize(device)
    start = time.perf_counter()
    loader = DataLoader(PairedDataset(rows, root, config['image_size']), batch_size=config['batch_size'], shuffle=False, num_workers=0)
    for batch_number, (pixels, titles, item_ids) in enumerate(loader):
        offset = batch_number * config['batch_size']
        assert list(item_ids) == [r['item_id'] for r in rows[offset:offset + len(item_ids)]]
        pixels = pixels.to(device)
        tokens = encoders.tokenizer(list(titles), padding=True, truncation=True, max_length=config['max_tokens'], return_tensors='pt')
        lengths.extend(len(ids) for ids in encoders.tokenizer(list(titles), truncation=False)['input_ids'])
        tokens = {k: v.to(device) for k, v in tokens.items()}
        image, text = encoders(pixels, tokens)
        images.append(image.cpu()); texts.append(text.cpu())
        if offset % (config['batch_size'] * 20) == 0:
            print(f'Features {offset}/{len(rows)}', flush=True)
    synchronize(device)
    result = dict(image=torch.cat(images), text=torch.cat(texts),
        labels=torch.tensor([config['classes'].index(r['label']) for r in rows]),
        ids=[r['item_id'] for r in rows], splits=[r['split'] for r in rows], key=key,
        extraction_seconds=time.perf_counter() - start, token_lengths=lengths)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, path)
    return result
