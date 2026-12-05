@echo off
setlocal
pushd "%~dp0..\..\.."
call start_app.cmd "work\hatch_match\demo\review.json"
popd
