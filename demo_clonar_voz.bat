@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "CONDA=%USERPROFILE%\miniconda3\condabin\conda.bat"
if not exist "%CONDA%" set "CONDA=%USERPROFILE%\anaconda3\condabin\conda.bat"
if not exist "%CONDA%" (
    echo No encuentro conda en miniconda3 ni anaconda3.
    pause
    exit /b 1
)
set "KMP_DUPLICATE_LIB_OK=TRUE"
set "COQUI_TOS_AGREED=1"
set "PYTHONUNBUFFERED=1"

call "%CONDA%" env list | findstr /b /c:"demo-voz " >nul
if errorlevel 1 (
    echo ============================================================
    echo  Primera vez: creando el entorno "demo-voz" ^(Python 3.12^)
    echo  Tarda 10-15 minutos. Solo hay que hacerlo una vez.
    echo ============================================================
    call "%CONDA%" create -n demo-voz python=3.12 -y || goto :error
    call "%CONDA%" install -n demo-voz -c conda-forge ffmpeg -y || goto :error
    call "%CONDA%" run -n demo-voz --no-capture-output pip install "torch==2.8.*" "torchaudio==2.8.*" "coqui-tts>=0.28" "transformers==4.57.*" gradio librosa soundfile pandas matplotlib xgboost tqdm six imageio-ffmpeg || goto :error
    call "%CONDA%" run -n demo-voz --no-capture-output pip install scikit-learn==1.9.1 || call "%CONDA%" run -n demo-voz --no-capture-output pip install scikit-learn
)

echo ============================================================
echo  Abriendo la demo en http://127.0.0.1:7860
echo  XTTS-v2 se carga en segundo plano ^(la primera vez descarga ~1,8 GB^).
echo  Cierra esta ventana para parar la demo.
echo ============================================================
call "%CONDA%" run -n demo-voz --no-capture-output python -m app.app || goto :error
exit /b 0

:error
echo.
echo Ha fallado un paso. Copia el error de arriba y pasaselo a Claude.
pause
exit /b 1
