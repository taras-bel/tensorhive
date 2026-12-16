call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cd /d D:\kali_blackarch_tools\implemented\rust\tensorhive
nvcc -O3 -std=c++17 -arch=sm_120 -I src/cuda/mmq -c src/cuda/mmq/mmq-instance-q2_k.cu -o docs/mmq-instance-q2k.obj
echo INSTANCE_EXIT=%ERRORLEVEL%
nvcc -O3 -std=c++17 -arch=sm_120 -I src/cuda/mmq -c docs/bench-mmq-q2k.cu -o docs/bench-mmq-q2k.obj
echo BENCH_EXIT=%ERRORLEVEL%
nvcc -O3 -std=c++17 -arch=sm_120 -o docs/bench-mmq-q2k.exe docs/bench-mmq-q2k.obj docs/mmq-instance-q2k.obj
echo LINK_EXIT=%ERRORLEVEL%
