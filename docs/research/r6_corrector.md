# A corrector trained on how lip reading goes wrong (round 6, r6/corrector)

Status: in progress. Numbers below are filled in as they are measured; see `eval/r6_corrector_results.log`.

## Question

About half of the sounds of English share their lip shape with another, so language knowledge has to fill in what
the camera cannot see. Today that knowledge is the beam search's language model (trained on TED-style text) and, with
`--context`, an untrained Qwen2.5-0.5B that re-ranks the 10 best sentences. An untrained general LLM "fixing" sentences
did nothing. Does a small model trained on how lip reading goes wrong do better? And is the beam's language model wrong
for dictation?

## Data

- **Dictation-style text** (`eval/r6_corrector_text.py`), split by document (2% dev, 2% test, `eval/r6_corrector_split.py`):
  SODA social chat (CC BY 4.0, 1.58M sentences), WildChat user turns (ODC-BY, English, non-toxic, 267k), OpenAssistant
  prompts (Apache 2.0, 30k), Dolly (CC BY-SA 3.0, 45k). Upper case, words and apostrophes, 3-20 words. No real e-mail
  corpus with a clear licence was used; SODA stands in for messages, WildChat/OASST for questions and technical chat.
- **Real video**: the open benchmark's dev part (`eval/openbench.py`, branch r6/openbench): 92 clips, 15 speakers,
  1200 words, 73 from FOSDEM 2021 talks (CC BY 2.0 BE, webcams) and 19 NASA (public domain). 87 clips have the true text
  before them. It is small: a change has to be about 2-3 points to be seen.
- **Leak check** (`eval/r6_corrector_leak.py`): no dev sentence is in the training text; the 6-word runs they share are
  stock phrases ("THANK YOU SO MUCH FOR INVITING").
