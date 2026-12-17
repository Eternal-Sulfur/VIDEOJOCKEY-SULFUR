# Crea el acceso directo "SULFUR" (con el logo) en la carpeta de SULFUR y en el Escritorio.
# Abre SULFUR con pythonw: sin ventana de consola, con la pantalla de carga del logo.
# Lo llaman INSTALL.bat y SULFUR.bat; tambien se puede correr a mano:
#   powershell -ExecutionPolicy Bypass -File herramientas\crear_acceso.ps1 "C:\ruta\a\SULFUR"
param([string]$Raiz = (Split-Path -Parent $PSScriptRoot))
$Raiz = (Resolve-Path $Raiz).Path
$pyw = Join-Path $Raiz '.venv\Scripts\pythonw.exe'
$ico = Join-Path $Raiz 'sulfur\assets\sulfur.ico'
if (-not (Test-Path $pyw)) { Write-Host 'Run INSTALL.bat first'; exit 1 }
$ws = New-Object -ComObject WScript.Shell
$destinos = @($Raiz, [Environment]::GetFolderPath('Desktop')) | Select-Object -Unique
foreach ($dir in $destinos) {
    if (-not $dir) { continue }
    $lnk = $ws.CreateShortcut((Join-Path $dir 'SULFUR.lnk'))
    $lnk.TargetPath = $pyw
    $lnk.Arguments = '-m sulfur'
    $lnk.WorkingDirectory = $Raiz
    $lnk.IconLocation = "$ico,0"
    $lnk.Description = 'SULFUR - node-based live visuals'
    $lnk.Save()
    Write-Host "Shortcut: $(Join-Path $dir 'SULFUR.lnk')"
}
