@echo off
setlocal
pushd "%~dp0"
if exist "sample\review.json" (
  call start_app.cmd "sample\review.json"
) else if exist "work\overlay_review\sample.json" (
  call start_app.cmd "work\overlay_review\sample.json"
) else if exist "work\inference_review\after\sample.json" (
  call start_app.cmd "work\inference_review\after\sample.json"
) else (
  call start_app.cmd "work\classifier_fix\sample.json"
)
popd
