# Puts a "Live Translator" shortcut on the desktop that runs start.bat, so the
# app (and its floating bubble) is always one double-click away.
#   powershell -ExecutionPolicy Bypass -File tools\create_desktop_shortcut.ps1
$root = Split-Path -Parent $PSScriptRoot
$link = Join-Path ([Environment]::GetFolderPath("Desktop")) "Live Translator.lnk"
$shell = New-Object -ComObject WScript.Shell
$s = $shell.CreateShortcut($link)
$s.TargetPath = Join-Path $root "start.bat"
$s.WorkingDirectory = $root
$s.WindowStyle = 7  # minimized: the batch window closes right away anyway
$s.IconLocation = (Join-Path $env:SystemRoot "System32\imageres.dll") + ",-5390"  # speech bubble
$s.Description = "Live Translator: start the app and its floating bubble"
$s.Save()
"Created: $link"
