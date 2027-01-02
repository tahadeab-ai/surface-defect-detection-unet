# Surface inspection demo screenshot evidence

The four original unmodified PNGs come from [qualification run 53130139227](https://github.com/tahadeab-ai/surface-defect-detection-unet/actions/runs/53130139227), exact commit `9d47c6f19fcffa3f0d3afae083c59588260e993f`, based on `e8a8d553906364bb89c8ce7fb9c948e6a5caea2d`. The stack used Gradio 6.34.0, Playwright 1.66.1 and Chromium 161.0.8219.4 (revision 1260). The actual run passed 46 source checks, 21 presentation cases, four missing-checkpoint browser layouts and loopback teardown; no model inference ran.

Each case exercised synthetic example selection and synthetic image upload, while the required checkpoint was absent. The [exact test fixture](https://github.com/tahadeab-ai/surface-defect-detection-unet/blob/9d47c6f19fcffa3f0d3afae083c59588260e993f/tests/demo_browser_fixture.py#L385-L425) generated a 96 × 64 uniform red image in its isolated workspace; the [app's sample generator](https://github.com/tahadeab-ai/surface-defect-detection-unet/blob/9d47c6f19fcffa3f0d3afae083c59588260e993f/app/app.py#L55-L79) produced synthetic demo textures, not benchmark examples. The four captures contain the repository's own interface and synthetic fixture content only; no user records, industrial dataset images, or third-party recording are included. Analyze remained disabled, the status identified unavailability, there was no analyzed submission, all metrics were placeholders, and the analyzed source/overlay/mask panels stayed empty. The screenshot is the full page: desktop viewport 1280 × 900 (captured 1280 × 909) and compact viewport 390 × 844 (captured 390 × 2031). Sampled title/status contrast was 14.89:1 in light and 17.42:1 in dark mode; this is not a complete accessibility audit.

The following exact source blobs were used by the qualification and verified unchanged at integrated main commit `7894cb5fe0fa0dc440493d0b59f11c66649568d0`. Later training/evaluation changes are outside the screenshot scope.

| Source path | Git blob SHA-1 |
| --- | --- |
| `app/app.py` | `0b701fa948574100183014b82612116f856ed642` |
| `src/inference.py` | `6fb30b3b9d7862bd5bce7127df80e23098e66e3a` |
| `requirements.txt` | `4e359e222a8d3860bdf94b8b5779711175f8b950` |
| `tests/test_demo_presentation.py` | `320542fbb4316ae90a10c9eca1dc5a11eac0edcc` |
| `tests/test_inference_admission.py` | `bba1b0ff7aabc7df65fbef0a33f25158a5d1b39f` |

| Original capture | Pixels | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| [missing-desktop-light.png](../assets/demo-ui/9d47c6f1/missing-desktop-light.png) | 1280 × 909 | 90697 | `5f5588c9010ff2d62cd2c4ce46248b583d45907a965eea795d377e4a2af09dab` |
| [missing-desktop-dark.png](../assets/demo-ui/9d47c6f1/missing-desktop-dark.png) | 1280 × 909 | 91622 | `f26988a81ba18a9e62cdda797e15c46cac669a55cccbf1b8dc59840bdaa1cf22` |
| [missing-compact-light.png](../assets/demo-ui/9d47c6f1/missing-compact-light.png) | 390 × 2031 | 91957 | `fd06589846ef72611261c84db1602f6a78b6977a011217a6ef0ba96249bc25fb` |
| [missing-compact-dark.png](../assets/demo-ui/9d47c6f1/missing-compact-dark.png) | 390 × 2031 | 93556 | `612b595222533a79e396b0cdd43bd9b7d8a3109f85bacea7da15b5f4261b820e` |

The original screenshot artifact was 341,066 bytes (SHA-256 `f42cd1bfb6e2657b413d3dc252181e436e13b8a0ac0f683028c243db85007f69`). Existing historical screenshots, metrics, figures, credits and licenses remain unchanged. These are local browser missing-checkpoint fixtures, not model-ready analysis, real industrial images, prediction accuracy, complete slider-reset verification, or production deployment.
