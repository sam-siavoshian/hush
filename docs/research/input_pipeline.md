# Input pipeline: face tracking, mouth crop, frame rate, resolution

Measured with the main model alone, unadapted, beam 10. The full numbers are in `eval/roi_results.log`; the scripts are `eval/roi_*.py`.
- Tuning used the first MEAD training clips per actor and 30 CREMA-D clips.
- Held-out results are on the canonical MEAD test clips (baseline 48.8% of words wrong on 60 clips).
- Brackets are 95% paired bootstrap intervals.

Overall: the pipeline already matches how the model was trained, and nothing tried beat it. A camera that delivers fewer than 25 frames per second is the one capture condition that clearly costs accuracy, so Hush now warns when that happens.

| Question | Result |
|---|---|
| MediaPipe landmarks against FAN (the detector family the model was trained with) | The crops differ by +1.7% in scale, -0.1° in rotation and under 1 px in position, far inside the training augmentation. With FAN-corrected landmarks, word errors went +1.1 points [-2.2, +5.1]: no gain. |
| Crop zoom, shift, smoothing window, sharpening, normalisation | All within noise. Turning off landmark smoothing is clearly worse. |
| 30 to 25 fps conversion | Picking the nearest frame by time beats blending and optical-flow interpolation. |
| Camera at 20 fps | **+4.7 points [+1.4, +8.4]** more words wrong. Nothing repaired it. |
| Camera at 15 fps | **+7.8 points [+0.4, +15.7]** more words wrong. |
| Motion blur (each frame averaged with the one before) | +4.9 points [-0.9, +11.9]. If a camera captures 60 fps, pick frames rather than average pairs. |
| Mouth size in the image | 25 px wide or more is as good as 100 px. At 19 px and below, accuracy drops. 1080p capture gives nothing over 720p. |

The low-frame-rate and blur results are simulated from 30 fps studio video. The direct test would be a real webcam take in dim light.

Not tested: a true 60 fps capture, and a laptop camera looking up at the face.
