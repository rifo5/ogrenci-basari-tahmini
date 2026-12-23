@echo off
cd /d "%~dp0"
if not exist "modeller\2_secilmis_oznitelikler\model_bilgisi.json" (
    echo Modeller bulunamadi, once deneyler calistiriliyor...
    python backend\tumunu_calistir.py
)
start "" pythonw frontend\app.py
