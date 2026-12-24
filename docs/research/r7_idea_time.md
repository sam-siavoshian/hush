# Round 7, computation and time: is there a new principle?

*Work in progress. Written before the first result (2026-12-24):*

**Candidate 1, time as a leak.** A speaker's brain is a language model that runs in real time, and an unexpected word costs it time. So how long a word takes says how unexpected it is, and the usual
split p(video | text) x p(text) is wrong: the channel depends on the prior. **Kill rule:** on the open benchmark's dev part, word timings from the sound. If timing (this word's time and the time of the word before) tells less than
**0.1 bit per word** about the word's surprise, beyond the word's length, how common it is and the person's pace, on people not used for the fit, the idea is dead for reading: ten words would give less than one bit.
