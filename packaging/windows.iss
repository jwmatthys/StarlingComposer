#ifndef AppVersion
  #error AppVersion must be supplied with /DAppVersion
#endif

[Setup]
AppId={{BD9241B3-6755-4A76-B339-B9B58AE8CD28}
AppName=Starling Composer
AppVersion={#AppVersion}
DefaultDirName={autopf}\StarlingComposer
DefaultGroupName=Starling Composer
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
LicenseFile=..\LICENSE
OutputDir=..\build\packages
OutputBaseFilename=StarlingComposer-{#AppVersion}-windows-x64-setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Files]
Source: "..\build\frozen\StarlingComposer\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Starling Composer"; Filename: "{app}\StarlingComposer.exe"
