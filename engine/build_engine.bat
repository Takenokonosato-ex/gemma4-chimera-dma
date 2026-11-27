@echo off
setlocal
cd /d "%~dp0"

if not defined CUDA_PATH  set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2"
if not defined HIP_PATH   set "HIP_PATH=C:\Program Files\AMD\ROCm\6.4"
if not defined VULKAN_SDK set "VULKAN_SDK=C:\VulkanSDK\1.4.357.0"
if not defined CUDA_ARCH  set "CUDA_ARCH=sm_89"
if not defined AMD_ARCH   set "AMD_ARCH=gfx1032"

if not defined VCVARS_BAT set "VCVARS_BAT=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
call "%VCVARS_BAT%" >nul || exit /b 1
set "PATH=%CUDA_PATH%\bin;%HIP_PATH%\bin;%VULKAN_SDK%\Bin;%PATH%"

echo === Compiling lm_head_q6k.comp -^> lm_head_q6k.spv (Vulkan SPIR-V) ===
glslc.exe -O lm_head_q6k.comp -o lm_head_q6k.spv || exit /b 1

echo === Building gemma4_rx570_vk.dll (Vulkan 1.3 Vocab-Parallel LM Head) ===
cl /nologo /O2 /EHsc /W3 /LD /I"%VULKAN_SDK%\Include" rx570_vk_backend.cpp /Fe:gemma4_rx570_vk.dll /link /LIBPATH:"%VULKAN_SDK%\Lib" vulkan-1.lib || exit /b 1

echo === Building gemma4_nv.dll (CUDA %CUDA_ARCH% Fused WMMA + Asymmetric TP) ===
nvcc -O3 -arch=%CUDA_ARCH% --use_fast_math --shared -o gemma4_nv.dll nv_backend.cu || exit /b 1

echo === Building gemma4_amd.dll (ROCm HIP %AMD_ARCH% sdot4 + Asymmetric TP) ===
call "%HIP_PATH%\bin\hipcc.bat" -O3 -ffast-math --offload-arch=%AMD_ARCH% -shared -o gemma4_amd.dll amd_backend.hip || exit /b 1

echo === Building gemma4_multidma.exe (3-GPU Heterogeneous Asymmetric TP + OpenAI Server) ===
cl /nologo /O2 /EHsc /W3 /Fe:gemma4_multidma.exe gemma4_engine.cpp /link ws2_32.lib || exit /b 1

del /q *.obj *.exp *.lib 2>nul
echo === BUILD SUCCESS ===
