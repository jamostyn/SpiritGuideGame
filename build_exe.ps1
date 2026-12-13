# Builds the standalone Windows game: dist\SpiritGuide.exe (one file, no Python needed), plus the two
# files a release publishes:
#   dist\SpiritGuide-windows-x64.exe          a copy under the release's name
#   dist\SpiritGuide-windows-x64.exe.sha256   its checksum
#
# The build tools (PyInstaller and the game's own libraries, all at the versions pinned in
# requirements-build.txt) go into a private .venv-build folder here. The game is not signed (that costs
# money): Windows SmartScreen may say "unknown publisher" the first time (More info > Run anyway).
#
# Run:  powershell -ExecutionPolicy Bypass -File build_exe.ps1

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root
$release = "SpiritGuide-windows-x64.exe"

if (-not (Test-Path ".venv-build\Scripts\python.exe")) { python -m venv .venv-build }
$py = Join-Path $root ".venv-build\Scripts\python.exe"
& $py -m pip install --quiet -r requirements-build.txt
if ($LASTEXITCODE -ne 0) { throw "Installing the build tools failed." }
& $py build_tools\collect_notices.py
if ($LASTEXITCODE -ne 0) { throw "Collecting the libraries' licences failed." }

$env:PYINSTALLER_CONFIG_DIR = Join-Path $root "build\.pyinstaller-cache"
& $py -m PyInstaller --noconfirm --clean build_tools\spirit_guide.spec
if ($LASTEXITCODE -ne 0) { throw "The build failed." }

# The built game must start and pass its own check: it builds the world and draws both views without a
# window. A windowed program has no console, so it writes its answer to a file in a throwaway data folder.
$check = Join-Path $root "build\self-test-data"
Remove-Item $check -Recurse -ErrorAction SilentlyContinue
$env:SPIRIT_GUIDE_DATA = $check
$test = Start-Process -FilePath "dist\SpiritGuide.exe" -ArgumentList "--self-test" -Wait -PassThru
Remove-Item Env:\SPIRIT_GUIDE_DATA
$result = Join-Path $check "self-test.txt"
if (Test-Path $result) { Get-Content $result }
if ($test.ExitCode -ne 0) {
    Write-Host "--- the app's own log (game.log) ---"
    Get-Content (Join-Path $check "game.log") -Tail 40 -ErrorAction SilentlyContinue
    throw "The built game failed its self-test (exit code $($test.ExitCode))."
}

Copy-Item "dist\SpiritGuide.exe" "dist\$release" -Force
$hash = (Get-FileHash "dist\$release" -Algorithm SHA256).Hash.ToLower()
Set-Content -Path "dist\$release.sha256" -Value "$hash  $release" -Encoding ascii
