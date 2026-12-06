@echo off
title Raspberry Pi 4B - IoT IDS Baslatici
cd /d "D:\Okul Projeleri\ag_proje"

docker info >nul 2>&1
if %errorlevel% equ 0 goto sunucu_baslat

echo Docker motoru arka planda uyandiriliyor...
start "" /min "C:\Program Files\Docker\Docker\Docker Desktop.exe"

:bekle
timeout /t 2 /nobreak >nul
docker info >nul 2>&1
if %errorlevel% neq 0 goto bekle

:sunucu_baslat
echo IDS sunucusu baslatiliyor...
docker compose up -d
if %errorlevel% neq 0 (
    echo Docker Compose baslatilirken hata olustu!
    pause
    exit /b 1
)
timeout /t 2 /nobreak >nul
start http://localhost:8002