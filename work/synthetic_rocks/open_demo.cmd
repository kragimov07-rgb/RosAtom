@echo off
setlocal
pushd "%~dp0..\.."
call start_app.cmd "work\synthetic_rocks\review.json"
popd
