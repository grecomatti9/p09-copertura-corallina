"""Computer Vision: rimappatura di target CoralscapesV2 e box da istanze.

Richiede NumPy e Pillow. Non scarica dati e non esegue modelli.
"""
from pathlib import Path
import argparse
import json

import numpy as np
from PIL import Image


def read_mask(path):
    path = Path(path)
    if path.suffix.lower() == '.npy':
        mask = np.load(path, allow_pickle=False)
    else:
        with Image.open(path) as image:
            if image.format == 'JPEG':
                raise ValueError('Una maschera JPEG è lossy: usare PNG/NPY originali, non anteprime web.')
            mask = np.asarray(image).copy()
    if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
        raise ValueError('Serve una maschera a un canale con ID interi, non un overlay RGB.')
    if mask.size == 0 or np.any(mask < 0):
        raise ValueError('La maschera deve essere non vuota e avere ID non negativi.')
    return mask


def semantic_target(mask, entries, task):
    """entries: dizionario indicizzato dagli ID originali come stringhe."""
    allowed = {0} | {int(k) for k in entries}
    unknown = set(int(x) for x in np.unique(mask)) - allowed
    if unknown:
        raise ValueError(f'ID non previsti per la versione fissata: {sorted(unknown)}')
    result = np.full(mask.shape, 255, dtype=np.uint8)
    for key, entry in entries.items():
        original_id = int(key)
        if task == 'semantic6':
            target = entry['p04_p15_train_id']
        elif task == 'coral_binary':
            target = entry['p09_train_id']
        else:
            raise ValueError(f'Task semantico non riconosciuto: {task}')
        result[mask == original_id] = target
    return result


def semantic_from_instances(mask, divisor=2000):
    """Encoding autore: stuff=ID semantico, thing=classe*2000+istanza."""
    return np.where(mask >= divisor, mask // divisor, mask)


def fish_boxes(mask, class_id=25, divisor=2000):
    """Box xywh degli ID individuali, senza unire pesci semanticamente vicini."""
    boxes = []
    for instance_id in np.unique(mask):
        if int(instance_id) // divisor != class_id:
            continue
        yy, xx = np.where(mask == instance_id)
        xmin, ymin, xmax, ymax = int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())
        boxes.append({
            'instance_id': int(instance_id),
            'category_id': class_id,
            'bbox': [xmin, ymin, xmax-xmin+1, ymax-ymin+1],
            'mask_area_pixels': len(xx),
        })
    return boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--task', choices=['semantic6', 'coral_binary', 'fish_boxes'], required=True)
    parser.add_argument('--source', choices=['semantic', 'instances'], default='semantic',
                        help='Per task semantici: interpretazione degli ID in ingresso.')
    parser.add_argument('--mapping', type=Path, default=Path(__file__).with_name('mappa_coralscapes_v2.json'))
    args = parser.parse_args()
    if args.task != 'fish_boxes' and args.output.suffix.lower() != '.png':
        raise ValueError('Il target di classe va salvato in PNG senza perdita, non JPEG.')
    if args.output.exists():
        raise FileExistsError(f'Output già esistente: {args.output}. Scegliere un nuovo nome.')
    mask = read_mask(args.input)
    if args.task == 'fish_boxes':
        objects = fish_boxes(mask)
        payload = {'bbox_format': 'xywh', 'class_name': 'fish', 'category_id_original': 25,
                   'height': mask.shape[0], 'width': mask.shape[1], 'objects': objects}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2)+'\n')
        print(f'{len(objects)} box derivate dalle istanze; ID originali, da adattare al detector.')
    else:
        mapping = json.loads(args.mapping.read_text())
        if args.source == 'instances':
            mask = semantic_from_instances(mask)
        result = semantic_target(mask, mapping['label_map'], args.task)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(result).save(args.output)
        print(f'Maschera target salvata; ignore=255, task={args.task}.')


if __name__ == '__main__':
    main()
