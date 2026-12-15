@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHON=%USERPROFILE%\miniconda3\envs\deepfake-voz\python.exe"
if not exist "%PYTHON%" (
    echo No encuentro el interprete Conda requerido: %PYTHON%
    pause
    exit /b 1
)
set "PATH=%USERPROFILE%\miniconda3\envs\deepfake-voz;%USERPROFILE%\miniconda3\envs\deepfake-voz\Scripts;%PATH%"
set "KMP_DUPLICATE_LIB_OK=TRUE"
set "COQUI_TOS_AGREED=1"
set "PYTHONUNBUFFERED=1"

echo ============================================================
echo  1/7  Entorno "deepfake-voz" con CUDA
echo ============================================================
"%PYTHON%" -c "import torch, sys; ok = torch.cuda.is_available(); print('Python:', sys.executable); print('GPU:', torch.cuda.get_device_name(0) if ok else 'NO DISPONIBLE'); sys.exit(0 if ok else 1)" || (
    echo PyTorch no ve la GPU. Sin GPU esto tardaria horas: pasale este mensaje a Claude.
    goto :error
)

echo ============================================================
echo  2/7  Generando clones XTTS-v2 para train, val y test
echo ============================================================
"%PYTHON%" data\anadir_xtts.py || goto :error

echo ============================================================
echo  3/7  Degradaciones del test (WhatsApp, llamada, ruido)
echo ============================================================
"%PYTHON%" data\create_degraded_test.py || goto :error

echo ============================================================
echo  4/7  Evaluando los modelos ACTUALES (solo edge-tts) con el test nuevo
echo       = resultado "motor no visto" para la memoria
echo ============================================================
"%PYTHON%" -m evaluation.evaluate_all --recompute --results-dir evaluation\results_solo_edge || goto :error

echo ============================================================
echo  5/7  Reentrenando el baseline y la CNN 2D
echo ============================================================
"%PYTHON%" models\cnn_spectral\reentrenar_cnn_y_baseline.py || goto :error

echo ============================================================
echo  6/7  Reentrenando Wav2Vec2
echo ============================================================
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
"%PYTHON%" -m models.wav2vec.train --epochs 10 --patience 3 || goto :error
set "HF_HUB_OFFLINE="
set "TRANSFORMERS_OFFLINE="

echo ============================================================
echo  7/7  Evaluacion final
echo ============================================================
"%PYTHON%" -m evaluation.evaluate_all --recompute || goto :error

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
