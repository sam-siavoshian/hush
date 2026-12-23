# Data requests only you can send

Each of these needs a real person: a name, an institution, or a click past a robot check. Ordered by what they would give
Hush. Nothing here has been sent. Fill in the parts in [brackets]; say honestly that Hush is an independent open-source
project if you have no university address.

## 1. SSR7000: the sentence texts (5 minutes, best value)

**What it gives us.** 7,484 silently mouthed English sentences on lip video, one native speaker. We already have the video
(Zenodo 16934924) and labels for 128 sentences. The public copy has no transcripts. With them we could measure how many
silent recordings a personal model needs, up to thousands, which nobody has published for a camera.

**To:** Naoki Kimura (address in the README of github.com/supernaiter/ssr7000)

> Subject: SSR7000: transcripts missing from the Zenodo copy, and one licence question
>
> Dear Dr. Kimura,
>
> I work on Hush, a free open-source program that reads silent speech from a webcam on the user's own computer. SSR7000 is
> the only public open-vocabulary silent lip video we have found, and I would like to report results on it with a citation of
> your LREC 2022 paper.
>
> The Zenodo record 16934924 has the lip and ultrasound videos, but splits/train/text and splits/valid/text contain only
> "_" in place of each sentence. Could you share transcript.txt (utterance name and text), or, if the WSJ0 text cannot be
> passed on, the list of WSJ0 utterance identifiers in the order you recorded them?
>
> Two short questions. The Zenodo record says CC BY 4.0 while the GitHub page says CC BY-NC 4.0: which one applies to the
> videos? And were the lip videos stored at 60 frames per second, so that the 30 fps files play at half speed?
>
> Thank you for making this corpus public.
>
> [name]

## 2. SoniSpeech (one click, about 8 GB for the first part)

**What it gives us.** One speaker, 9,000 everyday English sentences, each said aloud AND silently, laptop camera at 1080p.
This is exactly our setting, and the only set that isolates silence itself: same face, same camera, same sentence.
**How.** No form, but the download at https://doi.org/10.7298/xjjr-9m85 has a robot check, so a person has to click. One of
the nine zips is enough. The paper says CC BY-NC 4.0; the DOI record says CC BY 4.0. Treat it as non-commercial until the authors
confirm. Then: `python eval/silent_real.py build NAME manifest.tsv`.

## 3. TaL80 (one command on your own computer)

**What it gives us.** 81 English speakers, about 17 sentences each, aloud and silently, helmet lip camera (CC BY-NC 4.0). It would
tell us how much the silent gap differs between people. No form is needed; the server only speaks rsync, which this cloud machine
cannot use. The command is at the top of `eval/silent_real.py`.

## 4. AISHELL6-Whisper (form; needs an institutional address)

**What it gives us.** 121 Mandarin speakers, the same sentences spoken and whispered, colour and depth video (CC BY-NC-SA 4.0,
academic use only). It would repeat our 10-speaker whisper result on twelve times as many people. It cannot be used in the app.
**Where.** https://huggingface.co/datasets/SMIIP-lab/AISHELL6-Whisper asks for first and last name, affiliation and an
institutional e-mail. Only apply if you have one; do not enter an affiliation you do not hold.

> Intended use: measuring how lip movement differs between voiced and whispered speech, and testing methods that adapt a
> lip-reading model from one to the other. Results will be published as numbers only; no video, crops or trained weights
> will be passed on.

## 5. ReSSInt (letter)

**What it gives us.** Spanish speakers, among them people without a larynx, reading aloud and mouthing silently, webcam-like
1280x720 video at 30 fps. The nearest thing to Hush's most important users.

> Subject: Request for the ReSSInt video recordings
>
> Dear ReSSInt team,
>
> Your paper on cross-modal masking (arXiv 2606.09667) says that the video of the ReSSInt corpus is available on request. I work on Hush,
> a free open-source program that reads silently mouthed speech from an ordinary webcam, entirely on the user's computer. I would
> like to measure how lip movement differs between the audible and silent recordings of the same sentences, for speakers
> with and without a larynx.
>
> I would keep the videos on one encrypted machine, publish only aggregate numbers, and delete them when the work is done. Could
> you tell me the conditions of use, and whether an agreement needs an institution's signature?
>
> [name, affiliation or "independent developer"]

## 6. Silent Speech Challenge archive (letter)

**What it gives us.** A second silent English speaker: 2,342 TIMIT and 100 WSJ sentences with lip video at 60 fps. The public
folder https://ftp.espci.fr/pub/sigma/ named in the papers still exists but is empty.

> Subject: The Silent Speech Challenge archive at ftp.espci.fr/pub/sigma
>
> Dear Prof. Denby, dear Dr. Roussel,
>
> The folder ftp.espci.fr/pub/sigma, which your papers give as the home of the Silent Speech Challenge archive, is now empty. Is the archive
> still available somewhere? I would use the lip images and the transcripts to measure how well a lip-reading model trained on voiced
> speech reads silent speech, and would cite Cai et al. (2011) and Ji et al. (2018).
>
> [name]

## Not worth asking for now

- **AV Digits** (Petridis 2018; normal, whispered, silent): ten digits and ten phrases only, and its page is gone.
- **Public EMA and MRI sets** (mngu0, HPRC, USC-TIMIT, FROST-EMA, SAIT-EMA, the 2026 German EEG+EMA set): voiced speech only.
- **EMG-UKA, Gaddy's EMG set:** real silent speech, but muscle signals and no camera.
