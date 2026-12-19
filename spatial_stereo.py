"""Source-pixel GT-jump diagnostic using exact held-out target-policy actions."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
import torch
from prepare_stereo import CROP, seed_for
from stablebridge.backbone import CroCoStereoAdapter
from stablebridge.corruptions import corrupt_stereo
from stablebridge.stereo_datasets import discover_stereo_pairs, load_stereo_pair, center_crop_bounds
from stablebridge.treatments import core3_candidates_uint8, normalize_uint8_rgb


def jump_mask(gt, valid):
    edge = np.zeros_like(valid)
    for axis in (0,1):
        a=[slice(None),slice(None)]; b=a.copy()
        a[axis]=slice(None,-1);b[axis]=slice(1,None)
        a,b=tuple(a),tuple(b)
        jumps=valid[a]&valid[b]&(np.abs(gt[a]-gt[b])>2)
        edge[a]|=jumps;edge[b]|=jumps
    return edge & valid

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    args=p.parse_args();run=args.run
    data=dict(np.load(run/'features.npz'));held=dict(np.load(run/'model/heldout_predictions.npz'))
    test=held['split']=='test';rows=held['row_indices'][test];actions=held['action'][test]
    pairs={p.sample_id:p for p in discover_stereo_pairs(str(data['dataset']),args.root)}
    model=None
    cache=run/'spatial.parts';cache.mkdir(exist_ok=True)
    for j,(row,action) in enumerate(zip(rows,actions)):
        path=cache/f'{row:06d}.npz'
        if path.exists():
            saved = dict(np.load(path, allow_pickle=False))
            assert int(saved['row']) == row and int(saved['action']) == action
            for tag, act in (('raw', 0), ('selected', int(action))):
                overall = saved[tag][0]
                assert overall[0] == data['valid_pixels'][row]
                expected = [data['action_' + metric][row, act] for metric in ('abs_px', 'over_1px_percent', 'd1_percent')]
                np.testing.assert_allclose(overall[1:] / overall[0] * [1,100,100], expected, rtol=2e-6, atol=2e-5)
            continue
        if model is None:
            model=CroCoStereoAdapter(device='cuda').model.requires_grad_(False)
        left,right,gt,valid=load_stereo_pair(pairs[str(data['sample_id'][row])])
        # Compute jumps on native source pixels before center cropping; crop perimeter can use adjacent source labels.
        edge=jump_mask(gt,valid)
        y,x=center_crop_bounds(left.shape,CROP);region=np.s_[y:y+CROP[0],x:x+CROP[1]]
        gt,valid,edge=gt[region],valid[region],edge[region]
        condition=str(data['condition'][row]);severity=int(data['severity'][row])
        if condition!='clean':
            corrupt=corrupt_stereo(left,right,condition,severity=severity,seed=seed_for(str(data['dataset']),str(data['sample_id'][row]),condition,severity))
            left,right=corrupt.left,corrupt.right
        candidates=core3_candidates_uint8(left,right)
        scores=[]
        for act in sorted(set((0,int(action)))):
            a,b=candidates[act]
            pred=model(normalize_uint8_rgb(a[region]).to('cuda'),normalize_uint8_rgb(b[region]).to('cuda'))[0,0].float().cpu().numpy()
            error=np.abs(pred.astype(np.float64)-gt.astype(np.float64))
            masks=[valid,edge,valid&~edge]
            totals=np.array([[m.sum(),error[m].sum(),(error[m]>1).sum(),((error[m]>3)&(error[m]>0.05*np.abs(gt[m].astype(np.float64)))).sum()] for m in masks])
            expected=np.array([data['action_abs_px'][row,act],data['action_over_1px_percent'][row,act],data['action_d1_percent'][row,act]])
            got=totals[0,1:]/totals[0,0]*[1,100,100]
            np.testing.assert_allclose(got,expected,rtol=2e-6,atol=2e-5)
            scores.append(totals)
        with NamedTemporaryFile(dir=cache, suffix='.npz', delete=False) as handle:
            np.savez_compressed(handle,row=row,action=action,raw=scores[0],selected=scores[-1])
        Path(handle.name).replace(path)
        if j%10==0:print(f'{run}: {j+1}/{len(rows)}',flush=True)
    subsets={'native':data['condition'][rows]=='clean','corrupted':data['condition'][rows]!='clean'}
    subsets.update({c:data['condition'][rows]==c for c in np.unique(data['condition'][rows])})
    if str(data['dataset'])=='sintel':
        passes=np.array([s.split('/')[0] for s in data['sample_id'][rows]])
        for render in np.unique(passes):
            for name,m in list(subsets.items()):
                if '/' not in name:subsets[render+'/'+name]=m&(passes==render)
    records=[dict(np.load(cache/f'{row:06d}.npz')) for row in rows]
    output={'mask_definition':'Native source valid pixel with >2px GT disparity difference to at least one valid 4-connected adjacent source pixel; compute before cropping, no dilation. Interior denotes the valid complement, including pixels without any mapped valid neighbor; it is not an object-interior annotation. KITTI disp_occ_0 nonzero; Sintel excludes occlusion and outofframe.',
            'policies':'raw frozen CroCo and actual heldout trained target action; same native center crop and deterministic corruptions as release',
            'verification':'Each row/action overall Abs, >1px, D1 cross-checked against release feature archive rtol2e-6 atol2e-5', 'subsets':{}}
    for name,m in subsets.items():
        if not m.any():continue
        result={}
        for tag in ('raw','selected'):
            total=np.sum([records[k][tag] for k in np.flatnonzero(m)],axis=0)
            result[tag]={region:{'valid_pixels':int(v[0]),'abs_px':float(v[1]/v[0]) if v[0] else None,'over_1px_percent':float(100*v[2]/v[0]) if v[0] else None,'d1_percent':float(100*v[3]/v[0]) if v[0] else None} for region,v in zip(('overall','gt_jump','interior'),total)}
        output['subsets'][name]=result
    (run/'spatial.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print(run/'spatial.json',flush=True)

if __name__=='__main__':main()
