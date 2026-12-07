@echo off
set /p VIDEO_PATH="Video dosyasinin tam yolunu girin: "
python main.py --mode video --source "%VIDEO_PATH%"
pause
