"""Are the webcam sentences harder as text? And what is left of the webcam gap at equal text, sharpness and lip movement? Dev only.

    python eval/r6_webcam_text.py        # needs runs/dev_both.jsonl and why.json (eval/r6_openbench_why.py)

Per clip: bits per word from Qwen2.5-0.5B (Apache 2.0; it may know the NASA texts), bits per piece from Hush's own language model,
word pieces per word, words per second, how much the mouth picture changes from frame to frame (over its contrast).
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, torch
import hush.recognizer   # before openbench.py, which puts its own checkout first on the path
D = '/home/user/data/openbench'; OB = os.environ.get('OPENBENCH_REPO', '/home/user/ob')


def fit(X, k, n):
    b = np.zeros(X.shape[1])
    for _ in range(60):
        p = 1 / (1 + np.exp(-X @ b)); W = n * p * (1 - p) + 1e-9
        d = np.linalg.solve(X.T @ (W[:, None] * X) + 1e-3 * np.eye(len(b)), X.T @ (k - n * p) - 1e-3 * b); b += np.clip(d, -2, 2)
        if np.abs(d).max() < 1e-6: break
    return b


if __name__ == '__main__':
    import importlib.util as u
    q = u.spec_from_file_location('ob', f'{OB}/eval/openbench.py'); N = u.module_from_spec(q); q.loader.exec_module(N)
    rows = N.read_run(f'{D}/runs/dev_both.jsonl'); F = json.load(open(f'{D}/why.json')); C = '/home/user/data/webcam/text.json'
    T = json.load(open(C)) if os.path.exists(C) else {}
    todo = [r for r in rows if r['id'] not in T]
    if todo:
        torch.set_num_threads(4)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        name = 'Qwen/Qwen2.5-0.5B'; tk = AutoTokenizer.from_pretrained(name); lm = AutoModelForCausalLM.from_pretrained(name).eval()
        from hush.adapt import Tokenizer, normalize_text
        from hush.recognizer import Recognizer
        rec = Recognizer(beam=2); own = rec.beam_search.scorers['lm']; tok = Tokenizer(rec.token_list)
        for r in todo:
            text = r['ref'].lower(); ids = torch.tensor([[tk.eos_token_id] + tk(text)['input_ids']])
            with torch.no_grad():
                lp = lm(ids).logits[0, :-1].log_softmax(-1).gather(1, ids[0, 1:, None]).sum()
                p = tok(normalize_text(r['ref'])); x = torch.tensor([[len(rec.token_list) - 1] + p])
                h, _ = own.encoder(own.embed(x), own._target_mask(x)); lo = own.decoder(h)[0, :-1].log_softmax(-1).gather(1, x[0, 1:, None]).sum()
            y = np.load(f'{D}/clips/{r["id"]}.npy').astype(np.float32)[:, 30:80, 16:80]
            T[r['id']] = dict(bits=float(-lp / np.log(2) / r['words']), own=float(-lo / np.log(2) / r['words']), pieces=len(p) / r['words'],
                              rate=r['words'] / (r['end'] - r['start']), move=float(np.abs(np.diff(y, axis=0)).mean() / (y.std() + 1e-6)))
        json.dump(T, open(C, 'w'))
    for r in rows: r.update(F[r['id']]); r.update(T[r['id']])
    keys = ('bits', 'own', 'pieces', 'rate', 'move', 'sharp', 'shake', 'live_fps')
    A = [r for r in rows if r['kind'] != 'webcam']; B = [r for r in rows if r['kind'] == 'webcam' and r['face'] >= 200 and r['live_fps'] >= 20]
    print(f'{"median":10s}{"NASA":>10s}{"desk webcam":>14s}')
    for k in keys: print(f'{k:10s}{np.median([r[k] for r in A]):10.2f}{np.median([r[k] for r in B]):14.2f}')
    e = np.percentile([r['bits'] for r in A + B], [0, 25, 50, 75, 100]); print('\nWER by predictability of the text (bits per word, quarters of both groups together)')
    for a, b in zip(e[:-1], e[1:]):
        g = [[r for r in R if a <= r['bits'] <= b] for R in (A, B)]; print(f'{a:5.1f} to {b:5.1f}   NASA {N.wer(g[0]):5.1f}% ({len(g[0])} clips)   desk webcam {N.wer(g[1]):5.1f}% ({len(g[1])})')
    # the NASA error rate if its texts had the webcams' mix of difficulty, and the other way round
    w = lambda R: [len([r for r in R if a <= r['bits'] <= b]) / len(R) for a, b in zip(e[:-1], e[1:])]; cell = lambda R: [N.wer([r for r in R if a <= r['bits'] <= b]) for a, b in zip(e[:-1], e[1:])]
    print(f'NASA {N.wer(A):.1f}%; NASA with the webcams\' mix of texts {np.dot(w(B), cell(A)):.1f}%; desk webcams {N.wer(B):.1f}%; with NASA\'s mix {np.dot(w(A), cell(B)):.1f}%')
    R = A + B; S = sorted({r['speaker'] for r in R}); by = {s: [r for r in R if r['speaker'] == s] for s in S}; rng = np.random.default_rng(0)
    print('\nOdds of a wrong word on a webcam against NASA, at equal ... (95% interval over speakers), and per standard deviation of each')
    for use in ((), ('bits', 'own', 'pieces'), ('rate', 'move'), ('sharp', 'shake', 'live_fps'), keys):
        m = {k: np.mean([r[k] for r in R]) for k in use}; s = {k: np.std([r[k] for r in R]) for k in use}
        def go(R): return fit(np.column_stack([np.ones(len(R)), [float(r['kind'] == 'webcam') for r in R]] + [[(r[k] - m[k]) / s[k] for r in R] for k in use]), np.array([min(r['err'], r['words']) for r in R], float), np.array([r['words'] for r in R], float))
        b = go(R); Z = np.array([go([r for i in rng.integers(0, len(S), len(S)) for r in by[S[i]]]) for _ in range(400)]); lo, hi = np.exp(np.percentile(Z[:, 1], [2.5, 97.5]))
        print(f'{", ".join(use) or "nothing":60s} x{np.exp(b[1]):.1f} ({lo:.1f} to {hi:.1f})   ' + ' '.join(f'{k} x{np.exp(v):.2f}' for k, v in zip(use, b[2:])))
