"""Focused CPU behavioral checks. Test doubles are never used by training."""
import csv, io, math, os, random, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader
from transformers import Wav2Vec2Config, Wav2Vec2Model
import train

class FakeAudio(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.config=SimpleNamespace(num_hidden_layers=2,hidden_size=8); self.base=torch.nn.Linear(1,8)
    def forward(self,x,attention_mask=None,output_hidden_states=True):
        h=self.base(x[:,::4].unsqueeze(-1)); return SimpleNamespace(hidden_states=(h, h.sin(), h.square()))
    def _get_feat_extract_output_lengths(self,n): return (n+3)//4
class FakeText(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.config=SimpleNamespace(num_hidden_layers=2,hidden_size=8); self.embed=torch.nn.Embedding(20,8)
    def forward(self,input_ids,attention_mask=None,output_hidden_states=True):
        h=self.embed(input_ids); return SimpleNamespace(hidden_states=(h,h.sin(),h.square()))

def build_model():
    torch.manual_seed(7)
    with patch.object(train.Wav2Vec2Model,'from_pretrained',side_effect=lambda _:FakeAudio()), patch.object(train.AutoModel,'from_pretrained',side_effect=lambda _:FakeText()): return train.GrammarModel(8)

def batch():
    torch.manual_seed(9)
    return (torch.randn(2,32),torch.tensor([[1]*32,[1]*20+[0]*12]),torch.tensor([[1,2,3,4],[5,6,0,0]]),torch.tensor([[1,1,1,1],[1,1,0,0]]))

class AuditTests(unittest.TestCase):
    def test_01_frozen_and_layer_gradients(self):
        m=build_model().train(); self.assertFalse(m.audio_encoder.training); self.assertFalse(m.text_encoder.training)
        for w in (m.audio_weights,m.text_weights): self.assertAlmostEqual(w.softmax(0).sum().item(),1,places=6)
        m(*batch()).sum().backward()
        for e in (m.audio_encoder,m.text_encoder):
            self.assertTrue(all(not p.requires_grad and p.grad is None for p in e.parameters()))
        for w in (m.audio_weights,m.text_weights): self.assertGreater(w.grad.abs().sum().item(),1e-9)

    def test_02_gates_masks_cross_and_range(self):
        m=build_model().eval(); captured={}
        def transformer_hook(mod,args,kw): captured['mask']=kw['src_key_padding_mask'].detach().clone()
        def cross_hook(mod,args,kw): captured['cross']=(args,kw)
        def gate_hook(mod,args,out): captured['gates']=out.view(-1,3,8).softmax(1)
        hooks=[m.transformer.register_forward_pre_hook(transformer_hook,with_kwargs=True), m.cross.register_forward_pre_hook(cross_hook,with_kwargs=True),m.gate.register_forward_hook(gate_hook)]
        x,am,ids,tm=batch(); result=m(x,am,ids,tm)
        self.assertTrue(torch.allclose(captured['gates'].sum(1),torch.ones(2,8)))
        self.assertTrue(torch.equal((~captured['mask']).sum(1),m.audio_encoder._get_feat_extract_output_lengths(am.sum(1))))
        args,kw=captured['cross']; self.assertEqual(args[0].shape,(2,4,8)); self.assertEqual(args[1].shape,(2,8,8)); self.assertIs(args[1],args[2]); self.assertTrue(torch.equal(kw['key_padding_mask'],captured['mask']))
        self.assertTrue(torch.all((result>=1)&(result<=5)))
        for h in hooks: h.remove()

    def test_03_real_wav2vec_convolution_lengths(self):
        # Architecture is real Hugging Face Wav2Vec2, initialized locally for an isolated shape test.
        c=Wav2Vec2Config(hidden_size=16,num_hidden_layers=1,num_attention_heads=4,intermediate_size=32,conv_dim=(8,8,8,8,8,8,8),num_conv_pos_embedding_groups=4)
        m=Wav2Vec2Model(c).eval()
        with torch.no_grad():
            for length in (400,800,1600):
                output=m(torch.randn(1,length)).last_hidden_state
                self.assertEqual(output.shape[1],int(m._get_feat_extract_output_lengths(torch.tensor(length))))

    def test_04_padding_and_packed_gru(self):
        m=build_model().eval(); x,am,ids,tm=batch()
        with torch.no_grad():
            a=m(x,am,ids,tm)
            x[1,20:]=999; ids[1,2:]=19
            b=m(x,am,ids,tm)
            self.assertTrue(torch.allclose(a,b,atol=1e-6), (a,b))
            # Compare a short sequence alone with the same sequence packed alongside a longer one.
            short=m(x[1:,:20],am[1:,:20],ids[1:,:2],tm[1:,:2])
            self.assertTrue(torch.allclose(b[1:],short,atol=1e-6),(b,short))
        values=torch.tensor([[[2.,4.],[4.,6.],[999.,999.]]]); mask=torch.tensor([[1,1,0]])
        self.assertTrue(torch.equal(train.masked_mean(values,mask),torch.tensor([[3.,5.]])))

    def test_05_augmentation_workers(self):
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            path=Path(tmp)/'x.wav'; sf.write(path,np.sin(np.arange(1600)*.05).astype('float32'),16000)
            rows=[dict(path=str(path),text='x',score=2.,filename=str(i)) for i in range(4)]
            val=train.SpeechDataset(rows,.1,False); self.assertTrue(np.array_equal(val[0][0],val[1][0]))
            def run():
                loader=DataLoader(train.SpeechDataset(rows,.1,True),batch_size=1,num_workers=2,shuffle=False,worker_init_fn=train.seed_worker,generator=torch.Generator().manual_seed(42))
                return [x[0].numpy() for x in loader]
            first=run(); second=run()
            self.assertTrue(all(np.array_equal(a,b) for a,b in zip(first,second)))
            self.assertFalse(np.array_equal(first[0],first[1])); self.assertFalse(np.array_equal(first[0][0],val[0][0]))

    def test_05b_augmentation_precedes_resampling(self):
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            path=Path(tmp)/'native.wav'; sf.write(path,np.ones(800,dtype='float32')*.1,8000)
            row=dict(path=str(path),text='x',score=2.,filename='x')
            with patch('train.np.random.normal', wraps=np.random.normal) as noise:
                x=train.SpeechDataset([row],.1,True)[0][0]
            self.assertEqual(noise.call_args.args[2],800)
            self.assertEqual(len(x),1600)

    def test_06_optimizer_groups(self):
        m=build_model(); groups=train.optimizer_groups(m,1e-5,1e-3)
        self.assertEqual([(g['lr'],g['weight_decay']) for g in groups],[(1e-5,.01),(1e-5,0.),(1e-3,.01),(1e-3,0.)])
        ids=[id(p) for g in groups for p in g['params']]; self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(set(ids),{id(p) for p in m.parameters() if p.requires_grad})
        no_decay={id(p) for mod in m.modules() if isinstance(mod,torch.nn.LayerNorm) for p in mod.parameters(recurse=False)}
        for name,p in m.named_parameters():
            if not p.requires_grad: continue
            g=next(g for g in groups if any(q is p for q in g['params']))
            fast=name in ('audio_weights','text_weights') or name.startswith(('gate.','head.'))
            exempt=name.endswith('bias') or id(p) in no_decay or name in ('audio_weights','text_weights')
            self.assertEqual(g['lr'],1e-3 if fast else 1e-5,name); self.assertEqual(g['weight_decay'],0 if exempt else .01,name)

    def test_07_scheduler_one_per_update(self):
        p=torch.nn.Parameter(torch.ones(1)); opt=torch.optim.AdamW([p]); sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda n:1/(1+n))
        with patch.object(opt,'step',wraps=opt.step) as o, patch.object(sched,'step',wraps=sched.step) as s:
            for _ in range(4): p.grad=torch.ones_like(p); train.optimizer_update(opt,sched)
            self.assertEqual(o.call_count,4); self.assertEqual(s.call_count,4); self.assertEqual(sched.last_epoch,4)

    def test_08_global_metrics_and_order(self):
        class Identity(torch.nn.Module):
            def forward(self,input_values,**kwargs): return input_values[:,0]
        batches=[dict(input_values=torch.tensor([[1.],[3.]]),audio_mask=torch.ones(2,1),input_ids=torch.ones(2,1,dtype=torch.long),text_mask=torch.ones(2,1),scores=torch.tensor([2.,4.]),ids=['third','first']),dict(input_values=torch.tensor([[2.]]),audio_mask=torch.ones(1,1),input_ids=torch.ones(1,1,dtype=torch.long),text_mask=torch.ones(1,1),scores=torch.tensor([1.]),ids=['second'])]
        ids,y,p=train.evaluate(Identity(),batches,'cpu'); self.assertEqual(ids,['third','first','second'])
        pearson,rmse=train.metrics(y,p); self.assertAlmostEqual(pearson,float(np.corrcoef([2,4,1],[1,3,2])[0,1])); self.assertAlmostEqual(rmse,1.)
        # Existing real inference artifact from the executed checkpoint smoke run.
        if Path('preds_smoke.csv').exists():
            with open('dataset/csvs/train.csv',newline='') as f: original=[r['filename'] for r in list(csv.DictReader(f))[:4]]
            with open('preds_smoke.csv',newline='') as f: actual=[r['sample_id'] for r in csv.DictReader(f)]
            self.assertEqual(actual,original)

    def test_09_checkpoint_roundtrip(self):
        m=build_model().eval(); inputs=batch()
        with torch.no_grad(): before=m(*inputs)
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            path=Path(tmp)/'model.pt'; torch.save({'model':m.state_dict()},path)
            restored=build_model().eval(); restored.load_state_dict(torch.load(path,weights_only=True)['model'])
            with torch.no_grad(): after=restored(*inputs)
            self.assertTrue(torch.equal(before,after))

if __name__=='__main__': unittest.main(verbosity=2)
