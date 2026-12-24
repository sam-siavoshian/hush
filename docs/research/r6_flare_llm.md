**Finished elsewhere: the test was done and FLARE-LLM as a judge brought no gain; see `docs/research/r6_judge.md` on `main`. Below is only the first check.**

# Can FLARE-LLM vote with Hush? Step 1: can it run here at all

Checked on 2026-12-24. No clip has been read with it. **State: it would fit and be fast enough, but it is stopped:** this session was refused access
to the authors' code (`github.com/jxzhanggg/flare`), and the checkpoint alone does not say everything that is needed.

## What the checkpoint holds

`huggingface.co/Anony94/FLARE-checkpoints`, revision 4274a85, `lipreading_exp_2_large_face_lip_s2/checkpoints/checkpoint_4_60000.pt`, 622,244,623 bytes,
sha256 412a92e1591a5365... It was opened with a reader that runs none of the classes in the file.

| Part | In the file | Numbers |
|---|---|---|
| Adaptor from the video encoder to the language model | yes: 768 to 2,048 to 3,584, then a layer norm | 8.9 M |
| LoRA, rank 16, on all attention and feed-forward matrices of 28 layers and on the output layer | yes | 42.9 M |
| Video encoder | **no**; its settings name a fine-tuned Large encoder, by its path the same published `finetuned/checkpoint_last.pt` that Hush's FLARE option uses | - |
| Language model | **no** | - |

- **Base model:** the sizes (28 layers, 3,584 wide, 152,064 output words) fit Qwen2.5-7B, and the paper's footnote links `Qwen/Qwen2.5-7B`, the plain one, not
  Instruct. The file itself only says "qwen", and both have the same sizes.
- **Encoder:** frozen while the adaptor and the LoRA were trained (paper, appendix A.2), so the copy already here should do. To be confirmed by reading clips.

## Licences

- Checkpoint page: MIT. Same open question as for FLARE (part of its training video, LRS2 and AVYT-talking, is for non-commercial research only): `r6_flare.md`.
- Qwen2.5-7B: Apache-2.0, open download without a gate (15.2 GB, not fetched).

## Would it fit

This machine: 4 processor cores with matrix units, 15 GB memory, 25 GB free disk, no graphics card.

- **Memory:** in 16 bits the language model needs about 15 GB, too much. In 8 bits about 8 GB, which leaves room for the encoder and the Hush models.
- **Disk:** four files of up to 3.9 GB, converted one at a time and deleted: at most about 12 GB at once.
- **Speed, estimated:** I timed only the matrix work, on random numbers of the right sizes, in 8 bits: 2.1 s for 200 positions, 2.9 s for 300, 0.17 s for one. A
  6-second clip is 150 positions; scoring 20 candidate sentences adds roughly 300. So about 5 to 10 s per clip as a judge. Writing its own sentences would be slower.

## What is missing

These are in the authors' code, not in the checkpoint or the paper:

1. The text around the video (prompt, start and end marks) and where the video goes.
2. The function between the adaptor's two layers.
3. The LoRA scale (alpha).
4. How the training sentences were written (capitals, punctuation), which decides how a candidate must be spelled to be scored.

Each could be guessed and tried on clips. I did not: a wrong guess would look like a weak model, and trying many would be choosing on the results.
