"""Do speakers whose English sounds less standard to a speech recognizer also get read worse from the lips? Dev clips, with sound.

    python eval/r6_webcam_accent.py

Whisper small (MIT), on each clip's sound: p_en = its probability that the language is English; loss = its loss per token on the true
text. A foreign accent lowers p_en and raises the loss; so does a bad microphone, which the picture knows nothing about. Then the
odds of a wrong word, webcam against NASA, at equal p_en and loss, and WER within each group by p_en.
"""
import json, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hush.recognizer
import numpy as np, torch
D = '/home/user/data/openbench'; W = '/home/user/data/webcam'; OB = os.environ.get('OPENBENCH_REPO', '/home/user/ob')

if __name__ == '__main__':
    import importlib.util as u
    from eval.r6_webcam_text import fit
    q = u.spec_from_file_location('ob', f'{OB}/eval/openbench.py'); N = u.module_from_spec(q); q.loader.exec_module(N)
    rows = N.read_run(f'{D}/runs/dev_both.jsonl'); C = f'{W}/accent.json'; A = json.load(open(C)) if os.path.exists(C) else {}
    todo = [r for r in rows if r['id'] not in A]
    if todo:
        torch.set_num_threads(4)
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        P = WhisperProcessor.from_pretrained('openai/whisper-small'); M = WhisperForConditionalGeneration.from_pretrained('openai/whisper-small').eval()
        lang = torch.tensor(list(M.generation_config.lang_to_id.values())); en = M.generation_config.lang_to_id['<|en|>']; start = M.config.decoder_start_token_id
        head = [start, en, P.tokenizer.convert_tokens_to_ids('<|transcribe|>'), P.tokenizer.convert_tokens_to_ids('<|notimestamps|>')]
        for r in todo:
            raw = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-i', f'{D}/clips/{r["id"]}.mp4', '-ac', '1', '-ar', '16000', '-f', 'f32le', 'pipe:1'], capture_output=True).stdout
            x = P(np.frombuffer(raw, np.float32), sampling_rate=16000, return_tensors='pt').input_features
            with torch.no_grad():
                h = M.model.encoder(x); l = M(encoder_outputs=h, decoder_input_ids=torch.tensor([[start]])).logits[0, 0]
                t = P.tokenizer(' ' + r['text'], add_special_tokens=False).input_ids; y = torch.tensor([head + t])
                g = M(encoder_outputs=h, decoder_input_ids=y).logits[0, len(head) - 1:-1].log_softmax(-1).gather(1, y[0, len(head):, None]).mean()
            A[r['id']] = dict(p_en=float(l[lang].softmax(0)[(lang == en).nonzero()[0, 0]]), loss=float(-g)); json.dump(A, open(C, 'w'))
    F = json.load(open(f'{D}/why.json')); T = json.load(open(f'{W}/text.json'))
    for r in rows:
        r.update(F[r['id']]); r.update(T[r['id']]); r.update(A[r['id']]); r['foreign'] = -np.log10(max(1e-4, r['p_en'])); L = f'{W}/lips/{r["id"]}.json'
        r.update(json.load(open(L)))
    G = {'NASA': [r for r in rows if r['kind'] != 'webcam'], 'desk webcam': [r for r in rows if r['kind'] == 'webcam' and r['face'] >= 200 and r['live_fps'] >= 20]}; R = sum(G.values(), [])
    for k, v in G.items(): print(f'{k:12s} p(English) quarters {np.percentile([r["p_en"] for r in v], [10, 25, 50, 75]).round(3).tolist()}   loss {np.percentile([r["loss"] for r in v], [25, 50, 75]).round(2).tolist()}')
    for k, v in G.items():
        for key in ('p_en', 'loss'):
            e = np.percentile([r[key] for r in v], [0, 33, 67, 100]); print(f'{k:12s} WER by {key}: ' + '  '.join(f'{a:.2f}-{b:.2f}: {N.wer(g):.1f}% ({len({r["speaker"] for r in g})} speakers)' for a, b in zip(e[:-1], e[1:]) for g in [[r for r in v if a <= r[key] <= b]]))
    S = sorted({r['speaker'] for r in R}); by = {s: [r for r in R if r['speaker'] == s] for s in S}; rng = np.random.default_rng(0)
    for use in ((), ('foreign',), ('foreign', 'loss'), ('foreign', 'loss', 'work', 'detail', 'bits', 'own', 'shake')):
        m = {k: np.mean([r[k] for r in R]) for k in use}; s = {k: np.std([r[k] for r in R]) for k in use}
        def go(R): return fit(np.column_stack([np.ones(len(R)), [float(r['kind'] == 'webcam') for r in R]] + [[(r[k] - m[k]) / s[k] for r in R] for k in use]), np.array([min(r['err'], r['words']) for r in R], float), np.array([r['words'] for r in R], float))
        b = go(R); Z = np.array([go([r for i in rng.integers(0, len(S), len(S)) for r in by[S[i]]]) for _ in range(400)]); q = np.exp(np.percentile(Z, [2.5, 97.5], axis=0))
        print(f'{", ".join(use) or "nothing"}: webcam x{np.exp(b[1]):.1f} ({q[0, 1]:.1f} to {q[1, 1]:.1f}); ' + ', '.join(f'{k} x{np.exp(v):.2f} ({lo:.2f} to {hi:.2f})' for k, v, lo, hi in zip(use, b[2:], q[0, 2:], q[1, 2:])))
