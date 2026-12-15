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
set "RUN=call "%CONDA%" run -n detector-gpu --no-capture-output"

echo ============================================================
echo  1/7  Entorno "detector-gpu" con CUDA (solo la primera vez, 10-15 min)
echo ============================================================
call "%CONDA%" env list | findstr /b /c:"detector-gpu " >nul
if errorlevel 1 (
    call "%CONDA%" create -n detector-gpu python=3.12 -y || goto :error
    %RUN% pip install "coqui-tts>=0.28" "transformers==4.57.*" six imageio-ffmpeg librosa soundfile pandas numpy matplotlib seaborn tqdm xgboost joblib gradio "scikit-learn==1.9.1" || goto :error
    %RUN% pip install --force-reinstall --no-deps "torch==2.8.*" "torchaudio==2.8.*" --index-url https://download.pytorch.org/whl/cu126 || goto :error
)
%RUN% python -c "import torch, sys; ok = torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0) if ok else 'NO DISPONIBLE'); sys.exit(0 if ok else 1)" || (
    echo PyTorch no ve la GPU. Sin GPU esto tardaria horas: pasale este mensaje a Claude.
    goto :error
)

echo ============================================================
echo  2/7  Clones XTTS-v2 verificados con Whisper (unos 25-35 min)
echo ============================================================
%RUN% python data\anadir_xtts.py || goto :error

echo ============================================================
echo  3/7  Degradaciones del test (WhatsApp, llamada, ruido)
echo ============================================================
%RUN% python data\create_degraded_test.py || goto :error

echo ============================================================
echo  4/7  Evaluando los modelos ACTUALES (solo edge-tts) con el test nuevo
echo       = resultado "motor no visto" para la memoria
echo ============================================================
%RUN% python -m evaluation.evaluate_all --recompute --results-dir evaluation\results_solo_edge || goto :error

echo ============================================================
echo  5/7  Reentrenando el baseline y la CNN 2D
echo ============================================================
%RUN% python models\cnn_spectral\reentrenar_cnn_y_baseline.py || goto :error

echo ============================================================
echo  6/7  Reentrenando Wav2Vec2
echo ============================================================
%RUN% python -m models.wav2vec.train --epochs 10 --patience 3 || goto :error

echo ============================================================
echo  7/7  Evaluacion final
echo ============================================================
%RUN% python -m evaluation.evaluate_all --recompute || goto :error

echo.
echo ============================================================
echo  TODO TERMINADO. Ahora sube los resultados con GitHub Desktop
echo  (o con: git add -A ^&^& git commit -m "entrenamiento con XTTS" ^&^& git push)
echo  y comprime data\processed en un processed.zip nuevo para el equipo.
echo ============================================================
pause
exit /b 0

:error
echo.
echo Ha fallado un paso. Haz una captura de la ventana y pasasela a Aaron/Claude.
echo Se puede volver a lanzar: los clones ya hechos no se repiten.
pause
exit /b 1
