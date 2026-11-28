@echo off
setlocal
set CORE=core\arena.c core\math_ieee754.c core\weights_soa.c core\tokenizer_bpe.c core\transformer.c backends\backend_cpu_c99.c

if "%1"=="ocl" (
    cl /nologo /O2 /W4 /DBARE_ENABLE_OCL /Iinclude /Icore %CORE% backends\backend_ocl.c pal\pal_win32.c /Fe:barellm.exe
    goto :eof
)
if "%1"=="vk" (
    cl /nologo /O2 /W4 /DBARE_ENABLE_VK /Iinclude /Icore %CORE% backends\backend_vk_spv.c pal\pal_win32.c /Fe:barellm.exe
    goto :eof
)
if "%1"=="gpu" (
    cl /nologo /O2 /W4 /DBARE_ENABLE_OCL /DBARE_ENABLE_VK /Iinclude /Icore %CORE% backends\backend_ocl.c backends\backend_vk_spv.c pal\pal_win32.c /Fe:barellm.exe
    goto :eof
)
cl /nologo /O2 /W4 /Iinclude /Icore %CORE% pal\pal_win32.c /Fe:barellm.exe
