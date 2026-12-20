#!/usr/bin/env python3
"""Load SynGen YOLO-seg datasets through the real Ultralytics data pipeline.

This validates the consumer-facing image/label parser and segmentation tensors;
it does not train or evaluate a model.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',type=Path,required=True,help='SynGen output directory containing data.yaml')
    parser.add_argument('--imgsz',type=int,default=640)
    args=parser.parse_args()
    try:
        from ultralytics.data.dataset import YOLODataset
        from ultralytics.data.utils import check_det_dataset
    except ImportError as exc:
        raise SystemExit('Install Ultralytics and a compatible PyTorch/torchvision build first: {}'.format(exc))
    yaml_path=args.dataset/'data.yaml'
    if not yaml_path.is_file():
        raise SystemExit('Missing YOLO data.yaml: {}'.format(yaml_path))
    data=check_det_dataset(str(yaml_path),autodownload=False)
    names=data['names']; class_count=len(names)
    report={'ultralytics_version':None,'torch_version':None,'dataset':str(args.dataset.resolve()),
            'task':'segment','classes':names,'splits':{},'errors':[]}
    try:
        import ultralytics, torch
        report['ultralytics_version']=ultralytics.__version__
        report['torch_version']=torch.__version__
    except Exception: pass
    for split in ('train','val','test'):
        image_root=data.get(split)
        if not image_root:
            continue
        image_root=Path(image_root)
        if not image_root.is_dir():
            report['errors'].append('{} path missing: {}'.format(split,image_root)); continue
        image_files=[path for path in image_root.rglob('*')
                     if path.is_file() and path.suffix.lower() in
                     {'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp','.dng','.mpo'}]
        if not image_files:
            report['splits'][split]={'images':0,'instances':0,'polygon_segments':0,
                                     'loaded_sample_shape':None,'loaded_mask_shape':None,
                                     'status':'empty split skipped'}
            continue
        dataset=YOLODataset(img_path=str(image_root),imgsz=args.imgsz,batch_size=1,
                            data=data,task='segment',augment=False,rect=False)
        labels=dataset.get_labels()
        total_segments=0; total_classes=0
        for index,label in enumerate(labels):
            classes=label.get('cls')
            segments=label.get('segments')
            if classes is None or segments is None:
                report['errors'].append('{} sample {} missing segmentation labels'.format(split,index)); continue
            classes=classes.reshape(-1)
            if len(classes) != len(segments):
                report['errors'].append('{} sample {} class/segment count mismatch'.format(split,index))
            if len(classes) and (classes.min()<0 or classes.max()>=class_count):
                report['errors'].append('{} sample {} class index out of range'.format(split,index))
            for polygon in segments:
                if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon)<3:
                    report['errors'].append('{} sample {} has invalid polygon shape'.format(split,index))
                elif not ((polygon>=0).all() and (polygon<=1).all()):
                    report['errors'].append('{} sample {} polygon coordinates outside [0,1]'.format(split,index))
            total_segments += len(segments); total_classes += len(classes)
        sample=None
        if len(dataset):
            sample=dataset[0]
            image=sample.get('img'); masks=sample.get('masks')
            if image is None or tuple(image.shape)[0] != 3:
                report['errors'].append('{} Ultralytics image tensor has invalid shape'.format(split))
            if masks is None:
                report['errors'].append('{} Ultralytics did not return segmentation masks'.format(split))
        report['splits'][split]={
            'images':len(dataset),'instances':total_classes,'polygon_segments':total_segments,
            'loaded_sample_shape':list(sample['img'].shape) if sample and sample.get('img') is not None else None,
            'loaded_mask_shape':list(sample['masks'].shape) if sample and sample.get('masks') is not None else None,
        }
    print(json.dumps(report,indent=2))
    if report['errors']:
        raise SystemExit(1)

if __name__=='__main__': main()
