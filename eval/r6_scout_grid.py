"""FLARE against Hush on Lombard Grid front video (Zenodo 3736465, CC BY 4.0): a check of loading and cropping, not a benchmark
(six-word fixed grammar). Put some plain-speech clips (*_p_*.mov, from lombardgrid_front.zip) in one folder, then:

  python eval/r6_scout_grid.py CLIPS_DIR hush
  python eval/r6_scout_grid.py CLIPS_DIR flare --ckpt exp_22_2_large.pt --code FLARE_CHECKOUT/flare [--input both|lip|face]
"""
import argparse, glob, os, re, sys, time
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__))), os.path.dirname(os.path.abspath(__file__))]

NUM = 'ZERO ONE TWO THREE FOUR FIVE SIX SEVEN EIGHT NINE'.split()
A = dict(b='BIN', l='LAY', p='PLACE', s='SET'), dict(b='BLUE', g='GREEN', r='RED', w='WHITE'), dict(a='AT', b='BY', i='IN', w='WITH')
E = dict(a='AGAIN', n='NOW', p='PLEASE', s='SOON')


def reference(path):
    """s12_p_brwpza.mov -> BIN RED WITH P ZERO AGAIN"""
    c = os.path.basename(path)[:-4].split('_')[2]
    return ' '.join([A[0][c[0]], A[1][c[1]], A[2][c[2]], c[3].upper(), 'ZERO' if c[4] == 'z' else NUM[int(c[4])], E[c[5]]])


def digits_to_words(t):                                  # FLARE writes P4 where Hush writes P FOUR
    return ' '.join(re.sub(r'\d', lambda m: f' {NUM[int(m[0])]} ', t.upper()).split())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('clips'); ap.add_argument('model', choices=['hush', 'flare']); ap.add_argument('--ckpt'); ap.add_argument('--code')
    ap.add_argument('--input', default='both', choices=['both', 'lip', 'face']); ap.add_argument('--n', type=int, default=60); a = ap.parse_args()
    import jiwer
    from r6_scout_crops import both
    clips = [(reference(f), both(f)) for f in sorted(glob.glob(os.path.join(a.clips, '*.mov')))[:a.n]]; clips = [(r, c) for r, c in clips if c]
    if a.model == 'hush':
        from hush.recognizer import Recognizer; from hush.ensemble import SECOND_MODEL
        rec = Recognizer(beam=20, second_model=SECOND_MODEL); read = lambda lip, face: rec.decode(rec.encode(lip))[0]['text']
    else:
        from r6_scout_flare import Flare
        m = Flare.load(a.ckpt, f'{a.code}/data_demo/tsv_merge_face_lip_dataset/dict.wrd.txt', f'{a.code}/data_demo/bpe_model/spm_unigram1000.model')
        read = lambda lip, face: m.nbest(m.encode(None if a.input == 'face' else lip, None if a.input == 'lip' else face), 10)[0][0]
    t = time.time(); hyp = [digits_to_words(read(*c)) for _, c in clips]; ref = [r for r, _ in clips]
    print(a.model, a.input if a.model == 'flare' else '', len(clips), f'clips, WER {100 * jiwer.wer(ref, hyp):.1f}%, {(time.time() - t) / len(clips):.2f} s per clip')
    for r, h in list(zip(ref, hyp))[:8]: print('  ', r, '|', h)
