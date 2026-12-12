import torch
from train import GrammarModel, Collator, SpeechDataset, read_rows, move
ck=torch.load('audit_checkpoint.pt',map_location='cpu',weights_only=False)
m=GrammarModel(ck['dim'],ck['audio_model'],ck['text_model']).eval(); m.load_state_dict(ck['model'])
rows=read_rows('dataset','train','transcripts_smoke15.json',1)
b=Collator(ck['audio_model'],ck['text_model'])([SpeechDataset(rows,3)[0]])
with torch.no_grad(): first=m(**move(b,'cpu')).clone()
with torch.no_grad(): m.head[-1].bias.add_(1)
m.load_state_dict(torch.load('audit_checkpoint.pt',map_location='cpu',weights_only=False)['model']); m.eval()
with torch.no_grad(): second=m(**move(b,'cpu'))
assert torch.equal(first,second), (first,second)
print('PASS real checkpoint reload exact equality',first.tolist())
