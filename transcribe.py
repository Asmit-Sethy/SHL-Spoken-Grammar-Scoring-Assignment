import argparse, csv, json
from pathlib import Path
from faster_whisper import WhisperModel
from train import read_audio, select_rows

def main():
    p=argparse.ArgumentParser(); p.add_argument('--dataset',default='dataset'); p.add_argument('--cache',default='transcripts.json'); p.add_argument('--split',choices=['train','test','both'],default='both'); p.add_argument('--max_audio_sec',type=float,default=60); p.add_argument('--limit',type=int,default=0); p.add_argument('--subset_strategy',choices=['first','spread'],default='first')
    a=p.parse_args(); cache=Path(a.cache); data=json.loads(cache.read_text(encoding='utf8')) if cache.exists() else {}
    model=WhisperModel('tiny.en',device='cpu',compute_type='int8')
    for split in (['train','test'] if a.split=='both' else [a.split]):
        with (Path(a.dataset)/'csvs'/f'{split}.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
        if a.limit: rows=select_rows(rows,a.limit,a.subset_strategy if split=='train' else 'first')
        for i,row in enumerate(rows):
            name=row['filename']; key=f'{split}/{name}'
            if key in data: continue
            path=Path(a.dataset)/'audios'/split/(name if Path(name).suffix else name+'.wav')
            print(f'Transcribing {split} {i+1}/{len(rows)}: {name}',flush=True)
            segments,_=model.transcribe(read_audio(path,a.max_audio_sec),language='en',beam_size=1)
            text=' '.join(s.text.strip() for s in segments).strip()
            if not text: print(f'Whisper detected no speech for {key}; caching an empty transcript',flush=True)
            data[key]=text
            tmp=cache.with_suffix(cache.suffix+'.tmp'); tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8'); tmp.replace(cache)
if __name__=='__main__': main()
