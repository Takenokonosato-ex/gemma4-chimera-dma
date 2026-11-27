@echo off
setlocal
cd /d "%~dp0"

if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2"
if not defined HIP_PATH  set "HIP_PATH=C:\Program Files\AMD\ROCm\6.4"
set "PATH=%CUDA_PATH%\bin;%HIP_PATH%\bin;%PATH%"

.\gemma4_multidma.exe --server --host 127.0.0.1 --port 8000 --ctx 16384 --speculative on --graph 1 %*
