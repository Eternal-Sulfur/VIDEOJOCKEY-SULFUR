# Crea el acceso directo "SULFUR" (con el logo) en la carpeta de SULFUR y en el Escritorio.
# Abre SULFUR con pythonw: sin ventana de consola, con la pantalla de carga del logo.
# Lo llaman INSTALL.bat, SULFUR.bat y SULFUR mismo (sulfur/acceso.py, cuando cambia el logo).
#   powershell -ExecutionPolicy Bypass -File herramientas\crear_acceso.ps1 "C:\ruta\a\SULFUR"
# -Icono: archivo .ico a usar (por defecto sulfur\assets\sulfur.ico)
# -SoloExistentes: en el Escritorio solo reescribe el acceso si ya existe (no lo vuelve a crear)
param([string]$Raiz = (Split-Path -Parent $PSScriptRoot), [string]$Icono = "", [switch]$SoloExistentes)
$Raiz = (Resolve-Path $Raiz).Path
$pyw = Join-Path $Raiz '.venv\Scripts\pythonw.exe'
if (-not $Icono) { $Icono = Join-Path $Raiz 'sulfur\assets\sulfur.ico' }
if (-not (Test-Path $pyw)) { Write-Host 'Run INSTALL.bat first'; exit 1 }
$ws = New-Object -ComObject WScript.Shell
$escritorio = [Environment]::GetFolderPath('Desktop')
foreach ($dir in (@($Raiz, $escritorio) | Select-Object -Unique)) {
    if (-not $dir) { continue }
    $ruta = Join-Path $dir 'SULFUR.lnk'
    if ($SoloExistentes -and $dir -eq $escritorio -and $dir -ne $Raiz -and -not (Test-Path $ruta)) { continue }
    $lnk = $ws.CreateShortcut($ruta)
    $lnk.TargetPath = $pyw
    $lnk.Arguments = '-m sulfur'
    $lnk.WorkingDirectory = $Raiz
    $lnk.IconLocation = "$Icono,0"
    $lnk.Description = 'SULFUR - node-based live visuals'
    $lnk.Save()
    Write-Host "Shortcut: $ruta"
}
# pide a Windows que vuelva a leer los iconos
try { Start-Process -FilePath "$env:SystemRoot\System32\ie4uinit.exe" -ArgumentList '-show' -WindowStyle Hidden } catch {}
exit 0
