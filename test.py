import argparse, csv, math, random
import torch
from torch.utils.data import DataLoader
from train import common_args, read_rows, SpeechDataset, Collator, GrammarModel, evaluate, metrics, seed_all, seed_worker

def main():
    p=argparse.ArgumentParser(); common_args(p); p.add_argument('--split',default='test',choices=['train','test','validation']); p.add_argument('--subset',type=int,default=0); p.add_argument('--checkpoint',default='checkpoint.pt'); p.add_argument('--output',default='preds.csv')
    a=p.parse_args(); seed_all(a.seed)
    ck=torch.load(a.checkpoint,map_location=a.device,weights_only=False)
    if a.split == 'validation':
        opts=ck['args']
        rows=read_rows(a.dataset,'train',a.cache,opts.get('subset',0),opts.get('subset_strategy','first'))
        random.Random(opts['seed']).shuffle(rows)
        nval=max(1,min(len(rows)-1,round(len(rows)*opts['val_fraction'])))
        rows=rows[:nval]
    else:
        rows=read_rows(a.dataset,a.split,a.cache,a.subset)
    model=GrammarModel(ck['dim'],ck['audio_model'],ck['text_model']).to(a.device); model.load_state_dict(ck['model'])
    loader=DataLoader(SpeechDataset(rows,a.max_audio_sec),batch_size=a.batch_size,num_workers=a.num_workers,collate_fn=Collator(ck['audio_model'],ck['text_model']),worker_init_fn=seed_worker)
    ids,ys,ps=evaluate(model,loader,a.device)
    with open(a.output,'w',encoding='utf8',newline='') as f:
        w=csv.writer(f); w.writerow(['sample_id','true_score','predicted_score'])
        for i,y,pred in zip(ids,ys,ps): w.writerow([i,'' if math.isnan(y) else y,pred])
    pairs=[(y,p) for y,p in zip(ys,ps) if not math.isnan(y)]
    if pairs:
        y,pred=zip(*pairs); pearson,rmse=metrics(y,pred)
        l1=sum(abs(x-z) for x,z in pairs)/len(pairs); mse=sum((x-z)**2 for x,z in pairs)/len(pairs)
        opts=ck.get('args',{}); loss=opts.get('l1_weight',.5)*l1+opts.get('mse_weight',.5)*mse
        print(f'Labelled {len(pairs)}/{len(ys)}: L1={l1:.4f} MSE={mse:.4f} loss={loss:.4f} Pearson={pearson:.4f} RMSE={rmse:.4f}')
    else: print('Metrics unavailable: this CSV has no labels.')
    print('Wrote',a.output)
if __name__=='__main__': main()
