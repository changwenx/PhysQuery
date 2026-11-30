"""Evaluate a saved main-experiment checkpoint without training or plotting."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tools.main import load_yaml, sanitize_config, load_dataset, eval_epoch
from phystllm.models.physt_llm import PhySTLLM

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--data-dir',default=None)
    p.add_argument('--backbone',default=None)
    p.add_argument('--batch-size',type=int,default=None)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output',default='results/test_metrics.json')
    a=p.parse_args();cfg=sanitize_config(load_yaml(a.config))
    if a.data_dir:cfg['data']['data_dir']=a.data_dir
    if a.backbone:cfg['model']['gpt2_path']=a.backbone
    torch.manual_seed(int(cfg['train']['seed']));np.random.seed(int(cfg['train']['seed']))
    torch.backends.cuda.matmul.allow_tf32=bool(cfg['train'].get('tf32',False))
    torch.backends.cudnn.allow_tf32=bool(cfg['train'].get('tf32',False))
    d=cfg['data']
    arrays=load_dataset(d['data_dir'],d['dataset'],d['input_len'],d['output_len'],steps_per_day=cfg['model'].get('steps_per_day',288))
    xt,tod,dow,yt=arrays[8:12];adj,mean,std,n,c,split=arrays[12:]
    model=PhySTLLM(cfg['model'],d,n,c,adj_mx=adj).to(a.device)
    model.load_state_dict(torch.load(a.checkpoint,map_location=a.device,weights_only=True),strict=True)
    loader=DataLoader(TensorDataset(*(torch.from_numpy(x) for x in (xt,tod,dow,yt))),batch_size=a.batch_size or cfg['train']['eval_batch_size'],shuffle=False)
    values=eval_epoch(model,loader,a.device,mean,std,cfg['train'].get('mask_value',0),horizons=d.get('eval_horizons',[3,6,12]))
    result={k:dict(mae=float(v['mae']),rmse=float(v['rmse']),mape_pct=float(v['mape']*100),wmape_pct=float(v['wmape']*100)) for k,v in values.items()}
    result['protocol']={'dataset':d['dataset'],'windows':len(xt),'split':split,'checkpoint':str(a.checkpoint)}
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
