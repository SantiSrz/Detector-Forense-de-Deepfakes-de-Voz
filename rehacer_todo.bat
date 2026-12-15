@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "CONDA=%USERPROFILE%\miniconda3\condabin\conda.bat"
set "KMP_DUPLICATE_LIB_OK=TRUE"

echo ============================================================
echo  1/5  Preparando el entorno "xtts" (solo la primera vez)
echo ============================================================
call "%CONDA%" env list | findstr /b /c:"xtts " >nul
if errorlevel 1 (
    call "%CONDA%" create -n xtts python=3.12 -y || goto :error
    call "%CONDA%" install -n xtts -c conda-forge ffmpeg -y || goto :error
    call "%CONDA%" run -n xtts --no-capture-output pip install coqui-tts librosa soundfile pandas tqdm || goto :error
)

echo ============================================================
echo  2/5  Regenerando los clones XTTS (maximo 2 h 30 min)
echo ============================================================
call "%CONDA%" run -n xtts --no-capture-output python data\regenerar_xtts.py --train 200 --val 50 --max-minutes 150 || goto :error

echo ============================================================
echo  3/5  Reentrenando el baseline y la CNN 2D (codigo de Persona 2)
echo ============================================================
call "%CONDA%" run -n base --no-capture-output pip install xgboost || goto :error
call "%CONDA%" run -n base --no-capture-output python models\cnn_spectral\reentrenar_cnn_y_baseline.py || goto :error

echo ============================================================
echo  4/5  Reentrenando Wav2Vec2 con los clones nuevos
echo ============================================================
call "%CONDA%" run -n base --no-capture-output python -m models.wav2vec.train --epochs 10 --patience 3 || goto :error

echo ============================================================
echo  5/5  Repitiendo la evaluacion forense
echo ============================================================
call "%CONDA%" run -n base --no-capture-output python -m evaluation.evaluate_all --recompute || goto :error

echo.
echo TODO TERMINADO. Ya puedes cerrar esta ventana.
pause
exit /b 0

:error
echo.
echo *** Ha fallado el paso anterior. Copia el mensaje de error y pasaselo a Claude. ***
pause
exit /b 1
