; installer.iss
; -------------
; Inno Setup script — produces AIDeniose-Setup.exe
;
; Requires Inno Setup 6+: https://jrsoftware.org/isdl.php
; Run:   ISCC packaging\installer.iss
;
; The installer:
;   1. Installs the Tauri-built AI Denoiser app
;   2. Copies the PyInstaller-frozen backend server
;   3. Includes the denoiser.onnx model weights
;   4. Prompts to download VB-Cable (virtual audio driver) if not present
;   5. Creates Start Menu and Desktop shortcuts

#define MyAppName      "AI Denoiser"
#define MyAppVersion   "1.0.0"
#define MyAppPublisher "Your Name / Organisation"
#define MyAppURL       "https://github.com/yourname/ai-denoiser"
#define MyAppExeName   "AI Denoiser.exe"
#define VBCableURL     "https://download.vb-audio.com/Download_CABLE/VBCABLE_Driver_Pack43.zip"

[Setup]
AppId               = {{8D4A6E1F-3B2C-4D7E-9F5A-1C8B0E2D3F4A}}
AppName             = {#MyAppName}
AppVersion          = {#MyAppVersion}
AppPublisherURL     = {#MyAppURL}
AppSupportURL       = {#MyAppURL}
AppUpdatesURL       = {#MyAppURL}
DefaultDirName      = {autopf}\{#MyAppName}
DefaultGroupName    = {#MyAppName}
AllowNoIcons        = yes
LicenseFile         = ..\LICENSE
OutputDir           = ..\dist\installer
OutputBaseFilename  = AIDeniose-Setup-{#MyAppVersion}
SetupIconFile       = icon.ico
Compression         = lzma2/ultra64
SolidCompression    = yes
WizardStyle         = modern
PrivilegesRequired  = lowest
ArchitecturesAllowed= x64
UninstallDisplayIcon= {app}\{#MyAppExeName}

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "startupicon"; Description: "Launch automatically at Windows startup";     GroupDescription: "Other:"; Flags: unchecked

[Files]
; Tauri built app
Source: "..\gui\src-tauri\target\release\{#MyAppExeName}"; DestDir: "{app}"; Flags: ignoreversion

; PyInstaller backend bundle (entire directory)
Source: "..\dist\backend_server\*";        DestDir: "{app}\backend"; Flags: ignoreversion recursesubdirs

; ONNX model weights
Source: "..\model\checkpoints\denoiser.onnx"; DestDir: "{app}\model"; Flags: ignoreversion

; ONNX Runtime DLL (Windows)
Source: "..\audio_engine\onnxruntime\lib\onnxruntime.dll"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppName}";           Filename: "{app}\{#MyAppExeName}"
Name: "{group}\{cm:UninstallProgram,{#MyAppName}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}";     Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Registry]
; Add to startup
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; \
  ValueType: string; ValueName: "{#MyAppName}"; ValueData: """{app}\{#MyAppExeName}"""; \
  Flags: uninsdeletevalue; Tasks: startupicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; \
  Flags: nowait postinstall skipifsilent

[Code]
// ------------------------------------------------------------------
// VB-Cable check — prompt user to download if not installed
// ------------------------------------------------------------------
function IsVBCableInstalled(): Boolean;
var
  ResultCode: Integer;
begin
  // Check for the VB-Audio CABLE driver in the device manager
  Result := RegKeyExists(HKLM, 'SYSTEM\CurrentControlSet\Enum\SW\{eeab7790-c514-11d1-b42b-00805fc1270e}\{ddf4358e-bb2c-11d0-a42f-00a0c9223196}');
  if not Result then
    Result := RegKeyExists(HKLM, 'SOFTWARE\VB-Audio\Cable');
end;

procedure InitializeWizard();
begin
  if not IsVBCableInstalled() then begin
    MsgBox(
      'AI Denoiser requires a Virtual Audio Cable driver to route the cleaned audio to other applications (Zoom, OBS, etc.).'
      + #13#10#13#10
      + 'After installation, please download and install VB-Cable (free) from:'
      + #13#10
      + '{#VBCableURL}'
      + #13#10#13#10
      + 'Then select "CABLE Input (VB-Audio Virtual Cable)" as the output device in AI Denoiser.',
      mbInformation,
      MB_OK
    );
  end;
end;
