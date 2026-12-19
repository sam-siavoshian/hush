#!/bin/bash
# Re-creates eval/context_rescore.log from the cached n-best lists and LLM scores (see the header of that log for the steps before).
cd "$(dirname "$0")/.."; P=.venv/bin/python; L=eval/context_rescore.log
{
echo "=== Context-aware re-ranking of Hush's guesses on LRS3 (TED talks). $(date -u +%F) ==="
echo "Steps: eval/context_build.py (talk ids + true preceding text) -> eval/context_nbest_enc.py (beam-50 lists) -> eval/context_score.py (LLM scores) -> this."
echo "Context kinds: none | title (talk title) | s1 s2 s3 (true previous 1-3 sentences of the talk) | w100 w300 (true previous 100/300 words)"
echo "  | s2n25 s2n50 w100n25 (same, 25/50% of the words replaced/dropped at random) | w100b25 (same error rate, in bursts: 55% of sentences perfect)"
echo "  | snipT (true text of up to 3 earlier LRS3 test clips of the talk, not adjacent) | snipS (Hush's own top guess for those clips)"
echo
echo "################ 1. Main model alone (cached lists: eval/nbest_lrs3.jsonl beam 40, nbest2/base_300_200.jsonl beam 20), Qwen2.5-0.5B ################"
$P eval/context_rescore.py --setup single --kinds none,title,s1,s2,s3,w100,w300,s2n25,s2n50,w100n25,w100b25,snipT,snipS --examples w100
echo; echo "################ 2. Same lists, Qwen2.5-1.5B ################"
$P eval/context_rescore.py --setup single --lm Qwen2.5-1.5B --kinds none,w100 --examples zz
echo; echo "################ 3. Production models (two voting, 8-bit), beam 50, top 10, Qwen2.5-0.5B ################"
$P eval/context_rescore.py --setup prod50 --topk 10 --kinds none,s1,s2,s3,w100,s2n25,snipT,snipS --examples w100
echo; echo "################ 4. Production models, beam 50, top 50 ################"
$P eval/context_rescore.py --setup prod50 --topk 50 --kinds none,w100 --examples zz
echo; echo "################ 5. Production models, beam 20 (the app's setting; lists from eval/usr_nbest.py, LLM scores reused from 3-4) ################"
$P eval/context_rescore.py --setup prod --cache_setup prod50 --kinds none,w100 --examples zz
echo; echo "################ 6. Homophene expansion (eval/context_homophene.py --analyze): single-word look-alike swaps of the top 2 guesses ################"
$P eval/context_homophene.py --analyze | tail -n 5
echo; echo "################ 7. Speed (eval/context_speed.py; machine shared with other jobs, see 'load') ################"
echo "(the 4-thread line was measured while 6+ other processes competed for 4 cores: thread oversubscription, not representative)"; cat /home/user/data/ctx/speed.jsonl 2>/dev/null
} > $L 2>&1
echo wrote $L
