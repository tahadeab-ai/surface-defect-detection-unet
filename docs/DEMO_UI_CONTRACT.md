# Research demo interaction and visual qualification contract

## Product boundary

The local web demo shows a prediction (retained regions and image-pixel
coverage), not a quality acceptance, safety or industrial certification
decision. A readable checkpoint does not establish provenance, accuracy or
calibration. No regions retained at a chosen cutoff/filter setting does not
establish a defect-free surface. The programmatic legacy inference status
field remains for compatibility; the UI and overlay no longer show that
prototype verdict. Previously archived screenshots and figures are untouched
and do not demonstrate the revised UI.

## Interaction and accessibility

- The landing view has one visible model-readiness message, an image upload/
  paste input, optional collapsed settings and a single primary **Analyze
  image** button. Missing/unusable checkpoint disables the button.
- Picking an example, uploading or editing an image, or changing threshold/
  contour-area settings does not trigger inference. The synthetic examples
  are named texture controls, not benchmark or verified defect labels.
  Example selection loads the corresponding image and is configured to reset
  the probability cutoff to 0.50 and minimum contour area to 15 px². The
  missing-checkpoint browser qualification exercised an example click and
  image loading but did not deliberately change sliders and verify both
  reset values by interaction.
- The result panel is explicitly the **last analyzed submission**, not the
  current input widgets. It contains the original submitted image, predicted
  overlay, exact settings/dimensions, labelled region/coverage/time metrics,
  and optional binary mask. The callback retains a separate bounded copy of
  the event input, so a later widget edit does not relabel an in-flight
  result. No automatic resend. The queued explicit Analyze event limits
  concurrency to one and disallows another submission while that event is
  pending. A missing/invalid/failed submission clears the previous result,
  with no fabricated zero metrics, error internals, or verdict.
- Responsive Gradio Rows and Columns use minimum widths so narrow screens
  wrap instead of compressing image panels. Named example buttons replace
  the former narrow table. The metrics are labelled Regions, Mask coverage
  and Run time; the explanation distinguishes retained predictions, image-mask
  coverage and processing time. Empty results remain visible at a smaller
  height when the engine is unavailable at startup; model-ready panel
  dimensions are unchanged. The primary action and image/control labels
  are textual. Browser keyboard traversal, screen-reader behavior and
  physical performance remain unverified.

The design is informed by [Gradio Blocks](https://gradio.app/docs/gradio/blocks),
[Column wrapping](https://gradio.app/docs/gradio/column), and
[Image event semantics](https://gradio.app/docs/gradio/image).
[Cognex In-Sight's results queue](https://docs.cognex.com/isvs_2520/web/EN/InSight_EZ/Content/Topics/EZB/ezb-ui-hmi-results-queue.htm)
distinguishes earlier acquisitions from current settings; this demo uses an
explicit submitted-image snapshot, not a claim to reproduce commercial
sensor workflows. [Anomalib](https://github.com/open-edge-platform/anomalib)
is a mature anomaly-localization framework, not an accuracy comparison for
this supervised model.

## Verified qualification (model-free)

The exact source candidate at
[`9d47c6f1`](https://github.com/tahadeab-ai/surface-defect-detection-unet/commit/9d47c6f19fcffa3f0d3afae083c59588260e993f)
was qualified in
[GitHub Actions run 53130139227](https://github.com/tahadeab-ai/surface-defect-detection-unet/actions/runs/53130139227).
It binds the app, neutral overlay, presentation tests, exact Gradio requirement
and updated compatible source assertion, together with a separate
qualification-only fixture and workflow. It is not a production deployment
or a release.

| Evidence | Outcome and scope |
| --- | --- |
| Core dependency | Fresh Python 3.11 environment installed Gradio 6.34.0 from the pinned project requirement; exact CPU/browser qualification tools. The complete training requirements were not exercised. |
| Existing source safety checks | 46 passed. Source and synthetic boundary checks, not a live model. |
| Presentation checks | 21 passed. Actual presentation functions extracted from source, tiny synthetic NumPy inputs and controlled callbacks: invalid/unavailable settings/input, neutral labels, submitted snapshot ownership, failure clearing and event wiring. Overlay badge absence is source-level evidence. |
| Real missing-checkpoint browser | Four passed: desktop 1280×900 and compact 390×844, each light/dark. The genuine engine rejected an absent checkpoint; the real app ran locally on loopback, with no synthetic inference subclass. |
| Actual browser interactions | Named example selection loaded a synthetic 256×256 image; synthetic 96×64 upload loaded; no analysis request, disabled Analyze, empty submitted/overlay/mask and unavailable metrics, visible bounded labels and empty panels; mask panel opened; no horizontal page overflow. |
| Sampled text contrast | Title/model-unavailable status: 14.89:1 in both light cases and 17.42:1 in both dark cases. Samples are limited to these elements, not a complete accessibility audit. |
| Fixture isolation | Owned loopback-only private network/process scope; teardown passed. Four bounded synthetic screenshots and the receipt passed. No checkpoint download, real inspection data, public deployment or release. |

An earlier independently reviewed browser run of the same responsive UI
[`ed0a75a1`](https://github.com/tahadeab-ai/surface-defect-detection-unet/commit/ed0a75a1a963f5fb1a79c4b45f342ba62cb1f61c)
showed readable named examples and shorter missing-checkpoint pages: desktop
full-page height 1,149→909 px and compact height 2,618→2,031 px. These are
synthetic browser measurements, not mobile-native or throughput metrics.
The archived README images have not been replaced with the qualification
screenshots.

The verified output is limited to the genuine missing-checkpoint state.
No loaded model, prediction overlay pixels from real inference, real defect
recognition, calibration, trained weight provenance, or production readiness
has been established by these tests.

## Remaining qualification

A separate bounded model-free browser fixture can exercise successful
prediction presentation using a fixture-only deterministic segmenter in the
test process; no production fake-mode flag and no claimed real inference.
Preserve the existing input and output admission rules.

1. Verify actual keyboard focus traversal and screen-reader notifications,
   settings/mask open and close behavior, and exact slider reset after
   modifying both values and selecting an example. Current tests establish
   visible named controls and the missing-model mask opening, not a complete
   keyboard, screen-reader or slider workflow.
2. With the deterministic fixture, upload a distinct image and change
   settings. Verify zero calls until explicit Analyze, then one call and
   the corresponding submitted source/settings, retained regions and neutral
   mask coverage.
3. Hold a synthetic callback in flight, change upload and sliders, verify
   no implicit second call. The eventual result must retain the original
   submitted source/settings; a fresh explicit Analyze must use the new
   values. Test failure/invalid input clearing old results and unavailable
   metrics without exposed internal error details.
4. Verify actual rendered model-ready output has no baked quality verdict
   and no claim that no retained regions equals a defect-free surface.
   Review synthetic light/dark desktop/compact renders and contrast before
   declaring this interaction qualified.
5. Real checkpoint provenance, evaluation split and weight binding, actual
   inference accuracy, calibration, negative/defect cases, latency,
   throughput and industrial operational acceptance require separate
   independently reviewed experiments. Keep synthetic and weighted evidence
   distinct; do not publish or deploy a model on the basis of the UI checks.
