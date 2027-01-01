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
  are texture demonstrations, not benchmark or verified defect labels.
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
  wrap instead of compressing image panels. The primary action and all
  image/control labels are textual, not icon- or color-only. Browser keyboard,
  screen reader semantics, layout, actual contrast and physical performance
  are not proven by this source change.

The design is informed by [Gradio Blocks](https://gradio.app/docs/gradio/blocks),
[Column wrapping](https://gradio.app/docs/gradio/column), and
[Image event semantics](https://gradio.app/docs/gradio/image).
[Cognex In-Sight's results queue](https://docs.cognex.com/isvs_2520/web/EN/InSight_EZ/Content/Topics/EZB/ezb-ui-hmi-results-queue.htm)
distinguishes earlier acquisitions from current settings; this demo uses an
explicit submitted-image snapshot, not a claim to reproduce commercial
sensor workflows. [Anomalib](https://github.com/open-edge-platform/anomalib)
is a mature anomaly-localization framework, not an accuracy comparison for
this supervised model.

## Qualification plan (not executed yet)

The source-only CI uses the actual presentation function extracted from
source with tiny synthetic NumPy inputs and a controlled callback. It covers
unavailable/empty/invalid/oversize/invalid settings, neutral prediction
labels, exact submitted snapshot and its separation from the callback input,
failure clearing and event wiring. The overlay check is source-level only.
No actual Gradio render, model inference, weights, images from real
inspection, or performance claim follows from those tests.

Before visual/UI acceptance, run a separate cloud browser qualification
against the exact reviewed Gradio version (official documentation has
changed between major versions; select and pin the actual version in the
fixture). Use a private Linux runner and loopback-only server, no public
share or real checkpoints. A genuinely missing-checkpoint launch uses
the unchanged application entry point. For successful UI transitions use
a fixture-only deterministic segmenter inserted into the test process
before importing the actual app; do not add a production fake-mode flag,
and never present these synthetic results as real inference. Match the
application's existing input/output admission rules.

Required evidence:
1. 1280×900 and 390×844 browser viewports. Verify no horizontal overflow,
   clear readable model status, a single visible primary action, keyboard
   focus navigation, accessible upload/button/slider/output labels, and
   settings/mask panels expand and collapse. Review actual screenshots
   (light and dark browser preference where supported by the chosen
   version); do not assume visual quality from successful render alone.
2. Missing checkpoint: analysis disabled even after a synthetic upload or
   example selection, no model call, no mask, metrics remain unavailable.
3. With the synthetic fixture model: upload a distinct image and adjust
   settings, verify zero calls until explicit Analyze; one call/result,
   exact submitted source/settings and known neutral region/coverage.
4. Hold the first synthetic callback in flight, change the selected image
   and sliders, verify no implicit second call. The eventual result must
   show the original submitted source/settings and clearly be the last
   analyzed submission. A new explicit Analyze must use the new source and
   values; no previous response can be labelled as current input.
5. A separately injected failed callback or invalid submission clears all
   prior images and metrics, with no verdict or exposed exception internals.
   Empty/no-region is not labelled safe, passed, nominal or defect-free.
6. Actual rendered overlay must not contain a baked quality verdict. Record
   exact fixture calls and private synthetic screenshots only. No public
   artifacts, no benchmark generation, user data, real model transfer or
   release. A separate independently approved weighted/physical workflow
   is required for model performance and operational claims.
