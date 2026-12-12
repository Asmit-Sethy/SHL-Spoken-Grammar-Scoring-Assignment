import argparse, csv, json, math, os, random
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import AutoModel, AutoTokenizer, Wav2Vec2Model, Wav2Vec2FeatureExtractor

AUDIO_MODEL = 'facebook/wav2vec2-base-960h'
TEXT_MODEL = 'bert-base-uncased'

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def seed_worker(_):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed); np.random.seed(seed)

def read_audio(path, max_sec, return_native=False):
    try:
        with sf.SoundFile(str(path)) as f:
            sr = f.samplerate
            x = f.read(int(max_sec * sr), dtype='float32', always_2d=True).mean(axis=1)
    except (RuntimeError, sf.LibsndfileError):
        # Some supplied .wav files are actually MP4 containers. PyAV decodes by content.
        import av
        chunks = []
        with av.open(str(path)) as container:
            stream = container.streams.audio[0]
            sr = stream.rate
            resampler = av.AudioResampler(format='fltp', layout='mono', rate=sr)
            for frame in container.decode(stream):
                for mono in resampler.resample(frame):
                    chunks.append(mono.to_ndarray().reshape(-1))
                if sum(len(c) for c in chunks) >= max_sec * sr: break
        x = np.concatenate(chunks)[:int(max_sec * sr)] if chunks else np.array([], dtype=np.float32)
    if not len(x): raise ValueError(f'Empty audio: {path}')
    if return_native: return x, sr
    return resample_audio(x, sr)

def resample_audio(x, sr):
    if sr != 16000:
        g = math.gcd(sr, 16000); x = resample_poly(x, 16000//g, sr//g).astype(np.float32)
    return x

def select_rows(rows, limit, strategy='first'):
    if not limit or limit >= len(rows): return rows
    if strategy == 'first': return rows[:limit]
    if limit == 1: return [rows[len(rows)//2]]
    # Sample across the score-sorted rows, then retain their original CSV order.
    ranked = sorted(range(len(rows)), key=lambda i: float(rows[i]['label']))
    selected = {ranked[round(i*(len(rows)-1)/(limit-1))] for i in range(limit)}
    return [row for i,row in enumerate(rows) if i in selected]

def read_rows(root, split, cache, limit=0, strategy='first'):
    root = Path(root)
    with (root/'csvs'/f'{split}.csv').open(encoding='utf-8-sig', newline='') as f: rows = list(csv.DictReader(f))
    if limit: rows = select_rows(rows, limit, strategy)
    transcripts = json.loads(Path(cache).read_text(encoding='utf8')) if Path(cache).exists() else {}
    for row in rows:
        name = row['filename']; row['path'] = str(root/'audios'/split/(name if Path(name).suffix else name+'.wav'))
        key = f'{split}/{name}'
        if row.get('transcript', '').strip(): row['text'] = row['transcript']
        elif key in transcripts and isinstance(transcripts[key], str): row['text'] = transcripts[key]
        else: raise ValueError(f'Missing transcript for {key}; run transcribe.py first (cache: {cache}).')
        if not Path(row['path']).is_file(): raise FileNotFoundError(row['path'])
        row['score'] = float(row['label']) if row.get('label','').strip() else None
    return rows

class SpeechDataset(Dataset):
    def __init__(self, rows, max_sec, training=False): self.rows, self.max_sec, self.training = rows, max_sec, training
    def __len__(self): return len(self.rows)
    def __getitem__(self, idx):
        row = self.rows[idx]; x, sr = read_audio(row['path'], self.max_sec, return_native=True)
        if self.training:
            x = x * 10**(random.uniform(-6,6)/20)
            power = float(np.mean(x.astype(np.float64)**2))
            noise = np.random.normal(0, math.sqrt(power / 10**(random.uniform(15,30)/10)), len(x)).astype(np.float32)
            x = x + noise
        x = resample_audio(x, sr)
        return x, row['text'], row['score'], row['filename']

class Collator:
    def __init__(self, audio_model=AUDIO_MODEL, text_model=TEXT_MODEL):
        self.audio = Wav2Vec2FeatureExtractor.from_pretrained(audio_model)
        self.text = AutoTokenizer.from_pretrained(text_model)
    def __call__(self, batch):
        audio, text, scores, ids = zip(*batch)
        # Explicitly request masks, including for models whose feature extractor defaults to no mask.
        a = self.audio(list(audio), sampling_rate=16000, padding=True, return_attention_mask=True, return_tensors='pt')
        t = self.text(list(text), padding=True, truncation=True, max_length=512, return_tensors='pt')
        return {'input_values':a.input_values, 'audio_mask':a.attention_mask, 'input_ids':t.input_ids, 'text_mask':t.attention_mask,
                'scores':torch.tensor([float('nan') if s is None else s for s in scores], dtype=torch.float32), 'ids':ids}

def masked_mean(x, mask): return (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)

class GrammarModel(nn.Module):
    def __init__(self, d=128, audio_model=AUDIO_MODEL, text_model=TEXT_MODEL):
        super().__init__()
        if d % 4: raise ValueError('dimension must be divisible by 4')
        self.audio_encoder = Wav2Vec2Model.from_pretrained(audio_model)
        self.text_encoder = AutoModel.from_pretrained(text_model)
        for enc in (self.audio_encoder, self.text_encoder):
            enc.requires_grad_(False); enc.eval()
        self.audio_weights = nn.Parameter(torch.zeros(self.audio_encoder.config.num_hidden_layers+1))
        self.text_weights = nn.Parameter(torch.zeros(self.text_encoder.config.num_hidden_layers+1))
        self.audio_proj = nn.Linear(self.audio_encoder.config.hidden_size,d)
        self.text_proj = nn.Linear(self.text_encoder.config.hidden_size,d)
        self.transformer = nn.TransformerEncoderLayer(d,4,dim_feedforward=4*d,batch_first=True)
        self.audio_pool = nn.Linear(d,1)
        self.gru = nn.GRU(d,d//2,batch_first=True,bidirectional=True)
        self.text_pool = nn.Linear(2*d,d)
        self.cross = nn.MultiheadAttention(d,4,batch_first=True)
        self.cross_norm = nn.LayerNorm(d)
        self.gate = nn.Linear(3*d,3*d)
        self.head = nn.Sequential(nn.Linear(d,d),nn.ReLU(),nn.Dropout(0.1),nn.Linear(d,1))
    def train(self, mode=True):
        super().train(mode); self.audio_encoder.eval(); self.text_encoder.eval(); return self
    def forward(self, input_values, audio_mask, input_ids, text_mask):
        with torch.no_grad():
            ah = self.audio_encoder(input_values, attention_mask=audio_mask, output_hidden_states=True).hidden_states
            th = self.text_encoder(input_ids=input_ids, attention_mask=text_mask, output_hidden_states=True).hidden_states
        a = sum(w*h for w,h in zip(self.audio_weights.softmax(0),ah))
        t = sum(w*h for w,h in zip(self.text_weights.softmax(0),th))
        lengths = self.audio_encoder._get_feat_extract_output_lengths(audio_mask.sum(-1)).long().clamp(min=1,max=a.size(1))
        am = torch.arange(a.size(1),device=a.device)[None,:] < lengths[:,None]
        a = self.transformer(self.audio_proj(a), src_key_padding_mask=~am)
        ap = (a * self.audio_pool(a).squeeze(-1).masked_fill(~am, float('-inf')).softmax(1).unsqueeze(-1)).sum(1)
        t = self.text_proj(t); lens = text_mask.sum(1).cpu()
        t, _ = self.gru(pack_padded_sequence(t,lens,batch_first=True,enforce_sorted=False))
        t, _ = pad_packed_sequence(t,batch_first=True,total_length=text_mask.size(1))
        tm = text_mask.bool()
        tp = self.text_pool(torch.cat([masked_mean(t,tm),t.masked_fill(~tm.unsqueeze(-1),float('-inf')).max(1).values],dim=-1))
        cross, _ = self.cross(t,a,a,key_padding_mask=~am,need_weights=False)
        cp = masked_mean(self.cross_norm(t+cross),tm)
        sources = torch.stack([ap,tp,cp],dim=1)
        gates = self.gate(torch.cat([ap,tp,cp],dim=-1)).view(-1,3,ap.size(-1)).softmax(dim=1)
        return 1+4*torch.sigmoid(self.head((sources*gates).sum(1)).squeeze(-1))

def optimizer_groups(model, seq_lr, head_lr):
    no_decay = {id(p) for module in model.modules() if isinstance(module,nn.LayerNorm) for p in module.parameters(recurse=False)}
    groups = [dict(params=[],lr=lr,weight_decay=wd,names=[]) for lr in (seq_lr,head_lr) for wd in (0.01,0.0)]
    for name,p in model.named_parameters():
        if not p.requires_grad: continue
        fast = name in ('audio_weights','text_weights') or name.startswith(('gate.','head.'))
        exempt = name.endswith('bias') or id(p) in no_decay or name in ('audio_weights','text_weights')
        group = groups[2*int(fast)+int(exempt)]; group['params'].append(p); group['names'].append(name)
    ids = [id(p) for g in groups for p in g['params']]
    assert len(ids)==len(set(ids)) and set(ids)=={id(p) for p in model.parameters() if p.requires_grad}
    for i,g in enumerate(groups): print(f"Optimizer group {i+1}: lr={g['lr']} weight_decay={g['weight_decay']} tensors={len(g['params'])} parameters={sum(p.numel() for p in g['params'])}",flush=True); del g['names']
    return groups

def optimizer_update(optimizer, scheduler):
    """Advance the schedule exactly once for each optimizer update."""
    optimizer.step()
    scheduler.step()

def metrics(y,p):
    y=np.asarray(y); p=np.asarray(p)
    rmse=float(np.sqrt(np.mean((y-p)**2)))
    pearson=float(np.corrcoef(y,p)[0,1]) if len(y)>1 and np.std(y)>0 and np.std(p)>0 else float('nan')
    return pearson,rmse

def move(batch,device): return {k:v.to(device) for k,v in batch.items() if k in ('input_values','audio_mask','input_ids','text_mask')}

def evaluate(model,loader,device):
    model.eval(); ys=[]; ps=[]; ids=[]
    with torch.no_grad():
        for b in loader:
            ps.extend(model(**move(b,device)).cpu().tolist()); ys.extend(b['scores'].tolist()); ids.extend(b['ids'])
    return ids,ys,ps

def common_args(p):
    p.add_argument('--dataset',default='dataset'); p.add_argument('--cache',default='transcripts.json'); p.add_argument('--device',default='cpu'); p.add_argument('--batch_size',type=int,default=2); p.add_argument('--max_audio_sec',type=float,default=60); p.add_argument('--num_workers',type=int,default=2); p.add_argument('--seed',type=int,default=42)

def main():
    p=argparse.ArgumentParser(); common_args(p)
    p.add_argument('--epochs',type=int,default=3); p.add_argument('--dim',type=int,default=128); p.add_argument('--seq_lr',type=float,default=1e-5); p.add_argument('--head_lr',type=float,default=1e-3); p.add_argument('--l1_weight',type=float,default=.5); p.add_argument('--mse_weight',type=float,default=.5); p.add_argument('--val_fraction',type=float,default=.2); p.add_argument('--subset',type=int,default=0); p.add_argument('--subset_strategy',choices=['first','spread'],default='first'); p.add_argument('--checkpoint',default='checkpoint.pt'); p.add_argument('--audio_model',default=AUDIO_MODEL); p.add_argument('--text_model',default=TEXT_MODEL)
    args=p.parse_args(); seed_all(args.seed)
    if args.max_audio_sec <= 0 or args.epochs < 1 or not 0 < args.val_fraction < 1: p.error('Invalid duration, epochs, or validation fraction')
    rows=read_rows(args.dataset,'train',args.cache,args.subset,args.subset_strategy)
    if any(r['score'] is None or not 1<=r['score']<=5 for r in rows): raise ValueError('Training scores must be in [1,5]')
    random.Random(args.seed).shuffle(rows)
    if args.subset: rows=rows[:args.subset]
    if len(rows)<3: raise ValueError('Need at least three training samples')
    nval=max(1,min(len(rows)-1,round(len(rows)*args.val_fraction))); val,train=rows[:nval],rows[nval:]
    print(f'Train samples: {len(train)}; validation samples: {len(val)}',flush=True)
    collate=Collator(args.audio_model,args.text_model)
    gen=torch.Generator().manual_seed(args.seed)
    train_loader=DataLoader(SpeechDataset(train,args.max_audio_sec,True),batch_size=args.batch_size,shuffle=True,num_workers=args.num_workers,collate_fn=collate,worker_init_fn=seed_worker,generator=gen)
    val_loader=DataLoader(SpeechDataset(val,args.max_audio_sec),batch_size=args.batch_size,num_workers=args.num_workers,collate_fn=collate,worker_init_fn=seed_worker)
    model=GrammarModel(args.dim,args.audio_model,args.text_model).to(args.device)
    print('Frozen parameters:',sum(p.numel() for p in model.parameters() if not p.requires_grad),'trainable parameters:',sum(p.numel() for p in model.parameters() if p.requires_grad),flush=True)
    opt=torch.optim.AdamW(optimizer_groups(model,args.seq_lr,args.head_lr)); total=len(train_loader)*args.epochs; warm=max(1,int(.1*total)) if total>1 else 0
    def schedule(step):
        if warm and step<warm: return (step+1)/warm
        return .5*(1+math.cos(math.pi*min(1,(step-warm)/max(1,total-warm))))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,schedule)
    for epoch in range(args.epochs):
        model.train(); sums=np.zeros(4); count=0
        for i,b in enumerate(train_loader):
            print(f'Epoch {epoch+1}/{args.epochs} batch {i+1}/{len(train_loader)}',flush=True)
            opt.zero_grad(set_to_none=True); pred=model(**move(b,args.device)); target=b['scores'].to(args.device)
            l1=nn.functional.l1_loss(pred,target); mse=nn.functional.mse_loss(pred,target); loss=args.l1_weight*l1+args.mse_weight*mse
            loss.backward(); norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0); optimizer_update(opt, sched)
            n=len(target); sums += np.array([l1.item(),mse.item(),loss.item(),float(norm)])*n; count+=n
        _,y,pred=evaluate(model,val_loader,args.device); pearson,rmse=metrics(y,pred)
        print(f'Epoch {epoch+1}: L1={sums[0]/count:.4f} MSE={sums[1]/count:.4f} loss={sums[2]/count:.4f} grad_norm={sums[3]/count:.4f} Pearson={pearson:.4f} RMSE={rmse:.4f}',flush=True)
        torch.save({'model':model.state_dict(),'dim':args.dim,'audio_model':args.audio_model,'text_model':args.text_model,'epoch':epoch+1,'args':vars(args)},args.checkpoint)
        print('Saved',args.checkpoint,flush=True)
if __name__ == '__main__': main()
