"""Does somebody's training data show a person of report or sealed? Looks at one second of picture and up to 5 s of sound of every training segment
and compares face and voice with the benchmark's speakers. Runs on the benchmark machine only; prints addresses and times, never which part or who.

  python eval/r6_openbench_leakcheck.py run SEGMENTS.tsv [jobs]     # columns: page, video address, start, end, ... (a header line is fine)
  python eval/r6_openbench_leakcheck.py show SEGMENTS.tsv
"""
import sys, os, json, glob, subprocess, collections, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from eval.openbench import DATA, UA, code
from eval.r6_openbench_build import B, jload
OUT = f'{B}/leak_vectors.jsonl'
unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)


def segments(path):
    out = []
    for l in open(path):
        c = l.rstrip('\n').split('\t')
        try: out.append((c[0], c[1], float(c[2]), float(c[3])))
        except (ValueError, IndexError): continue
    return out


def one(s):
    from eval.r6_openbench_build import all_faces, embed, voice, mouth
    page, url, a, b = s; k = f'{url}|{a:g}'; q = f'{B}/leak_{code(k)}.s16'; t = a + 0.2; L = min(5.0, b - a - 0.2); r = dict(k=k, page=page, a=a, b=b)
    try:
        p = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-user_agent', UA, '-ss', f'{t:.2f}', '-t', f'{L:.2f}', '-i', url, '-map', '0:v:0', '-vf', 'fps=1,scale=1280:720:force_original_aspect_ratio=decrease:flags=area,pad=1280:720', '-f', 'rawvideo', '-pix_fmt', 'bgr24', 'pipe:1',
                            '-map', '0:a:0', '-ac', '1', '-ar', '16000', '-f', 's16le', '-y', q], capture_output=True, timeout=90)
        V = np.frombuffer(p.stdout, np.uint8); V = V[:V.size // 2764800 * 2764800].reshape(-1, 720, 1280, 3); E = []
        for f in V[:3]:
            F = all_faces(f)
            if F: E.append(embed(f, F[0]))
        x = np.fromfile(q, np.int16).astype(np.float32)
        if E: r['face'] = unit(np.mean(E, 0)).round(4).tolist()
        if len(x) > 16000: r['voice'] = voice(x)
    except Exception as e: r['err'] = str(e)[:80]
    finally:
        if os.path.exists(q): os.remove(q)
    return r


def speakers():
    """(part, speaker) -> (mean face, mean voice) of the benchmark's speakers, report and sealed; other parts with LEAK_PARTS=dev."""
    X = {code(c['id']): c for c in map(jload, glob.glob(f'{B}/clip/*.json')) if 'emb' in c}; V = {code(k): v['voice'] for k, v in jload(f'{B}/lips.json').items()}; G = collections.defaultdict(list)
    for s in os.environ.get('LEAK_PARTS', 'report,sealed').split(','):
        for l in open(f'{B}/draft_{s}.jsonl'): c = json.loads(l); G[(s, c['speaker'])].append(c.get('was') or code(c['id']))
    return {k: (unit(np.mean([unit(X[i]['emb']) for i in v], 0)), unit(np.mean([V[i] for i in v], 0))) for k, v in G.items()}


if __name__ == '__main__':
    S = segments(sys.argv[2]); have = {json.loads(l)['k']: json.loads(l) for l in open(OUT)} if os.path.exists(OUT) else {}
    if sys.argv[1] == 'run':
        from multiprocessing import get_context
        J = [s for s in S if f'{s[1]}|{s[2]:g}' not in have]; t = time.time(); print(len(J), 'segments to look at', flush=True)
        with get_context('spawn').Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 5, maxtasksperchild=100) as p, open(OUT, 'a') as f:
            for n, r in enumerate(p.imap_unordered(one, J, chunksize=2)):
                f.write(json.dumps(r) + '\n'); f.flush(); have[r['k']] = r
                if n % 100 == 0: print(n, round(time.time() - t), 's', flush=True)
    P = speakers(); K = list(P); Fm = np.stack([P[k][0] for k in K]); Vm = np.stack([P[k][1] for k in K]); R = [have[f'{s[1]}|{s[2]:g}'] for s in S if f'{s[1]}|{s[2]:g}' in have]
    print(len(R), 'of', len(S), 'segments compared;', sum('face' in r for r in R), 'with a face,', sum('voice' in r for r in R), 'with a voice'); T = collections.defaultdict(list)
    for r in R:
        f = Fm @ np.array(r['face']) if 'face' in r else np.full(len(K), -1.); v = Vm @ np.array(r['voice']) if 'voice' in r else np.full(len(K), -1.)
        hit = (f >= 0.5) | (v >= 0.6) | ((f >= 0.36) & (v >= 0.45)); i = int(np.argmax(np.where(hit, f + v, -9))); T[r['page']].append((bool(hit.any()), round(float(f[i]), 2), round(float(v[i]), 2), r['a'], r['b'], K[i] if hit.any() else None))
    n = 0
    for page, h in sorted(T.items(), key=lambda x: -max((a[1] + a[2]) if a[0] else -9 for a in x[1])):
        q = [a for a in h if a[0]]
        if q: n += 1; print(page, f'{len(q)} of {len(h)} segments', ' '.join(f'{a[3]:g}-{a[4]:g}(face {a[1]} voice {a[2]})' for a in sorted(q, key=lambda a: -a[1] - a[2])[:4]))
    print(n, 'of', len(T), 'talks have a match')
