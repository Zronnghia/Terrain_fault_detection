@echo off
setlocal
set "PROJ=%~1"
if "%PROJ%"=="" set "PROJ=%~dp0.."
set "ENVNAME=%~2"
if "%ENVNAME%"=="" set "ENVNAME=esp32s3_uart"
set "PORT=%~3"
if "%PORT%"=="" set "PORT=COM3"

set "PIO_EXE="
set "PIO_ARG="
if exist "%USERPROFILE%\.platformio\penv\Scripts\pio.exe" (
  set "PIO_EXE=%USERPROFILE%\.platformio\penv\Scripts\pio.exe"
) else (
  where pio >nul 2>nul
  if not errorlevel 1 (
    set "PIO_EXE=pio"
  ) else (
    set "PIO_EXE=python"
    set "PIO_ARG=-m platformio"
  )
)

set "ESP_EXE="
set "ESP_SCRIPT="
set "ERASE_CMD=erase-flash"
set "WRITE_CMD=write-flash --flash-mode dio --flash-freq 40m --flash-size 16MB"
if exist "%USERPROFILE%\.platformio\packages\tool-esptool\esptool.exe" (
  set "ESP_EXE=%USERPROFILE%\.platformio\packages\tool-esptool\esptool.exe"
) else (
  set "ESP_SCRIPT=%USERPROFILE%\.platformio\packages\tool-esptoolpy\esptool.py"
  set "ERASE_CMD=erase_flash"
  set "WRITE_CMD=write_flash --flash_mode dio --flash_freq 40m --flash_size 16MB"
  if exist "%USERPROFILE%\.platformio\penv\Scripts\python.exe" (
    set "ESP_EXE=%USERPROFILE%\.platformio\penv\Scripts\python.exe"
  ) else (
    set "ESP_EXE=python"
  )
)

set "BOOTAPP="
for /d %%D in ("%USERPROFILE%\.platformio\packages\framework-arduinoespressif32*") do (
  if exist "%%~D\tools\partitions\boot_app0.bin" set "BOOTAPP=%%~D\tools\partitions\boot_app0.bin"
)

set "BL=%~dp0bootloader_xmc_0x207018.bin"
pushd "%PROJ%" || goto :fail
set "B=.pio\build\%ENVNAME%"
echo === 1/3 Bien dich %PROJ% (env %ENVNAME%) ===
"%PIO_EXE%" %PIO_ARG% run -e %ENVNAME% || goto :fail
if not exist "%B%\partitions.bin" echo Khong thay %B%\partitions.bin & goto :fail
if not exist "%B%\firmware.bin" echo Khong thay %B%\firmware.bin & goto :fail
if not exist "%BOOTAPP%" echo Khong thay boot_app0.bin trong packages\framework-arduinoespressif32* & goto :fail
if not exist "%BL%" echo Khong thay %BL% & goto :fail

echo === 2/3 Xoa flash (%PORT%) ===
if defined ESP_SCRIPT (
  "%ESP_EXE%" "%ESP_SCRIPT%" --chip esp32s3 --port %PORT% --baud 921600 %ERASE_CMD% || goto :fail
) else (
  "%ESP_EXE%" --chip esp32s3 --port %PORT% --baud 921600 %ERASE_CMD% || goto :fail
)

echo === 3/3 Ghi bootloader da va + bang phan vung + firmware (DIO 40 MHz, 16 MB) ===
if defined ESP_SCRIPT (
  "%ESP_EXE%" "%ESP_SCRIPT%" --chip esp32s3 --port %PORT% --baud 921600 %WRITE_CMD% 0x0 "%BL%" 0x8000 "%B%\partitions.bin" 0xe000 "%BOOTAPP%" 0x10000 "%B%\firmware.bin" || goto :fail
) else (
  "%ESP_EXE%" --chip esp32s3 --port %PORT% --baud 921600 %WRITE_CMD% 0x0 "%BL%" 0x8000 "%B%\partitions.bin" 0xe000 "%BOOTAPP%" 0x10000 "%B%\firmware.bin" || goto :fail
)

echo.
echo XONG. Mo monitor:  "%PIO_EXE%" %PIO_ARG% device monitor -b 115200 -p %PORT%
echo Neu thay dong "boot: ..." va khong con "XMC flash startup fail" la bootloader da qua.
popd
exit /b 0
:fail
echo.
echo LOI o buoc tren.
popd
exit /b 1
