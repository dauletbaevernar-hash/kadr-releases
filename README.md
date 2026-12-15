# Kadr: ready-made builds

This repository holds the ready-made builds of the Kadr video editor. Kadr checks it by itself and offers to update (Help → "Check for updates…").

## Install on a Mac (Apple Silicon)

1. Open the [latest release](../../releases/latest) and download `Kadr-…-macos-arm64.dmg`.
2. Open it and drag Kadr into Applications.
3. On first launch macOS may say the developer can't be verified: open System Settings → Privacy & Security and click "Open Anyway".

After that, updates install from inside the app.

## Install on Windows (64-bit)

1. Open the [latest release](../../releases/latest) and download `Kadr-…-windows-x64-setup.exe`.
2. Run it. No administrator rights are needed: Kadr installs into your user folder and appears in the Start menu.
3. Windows may show "Windows protected your PC": Kadr isn't signed yet. Click "More info", then "Run anyway".

You can also skip installing: download `Kadr-…-windows-x64.zip`, unzip it and open `kadr.exe`. Either way, updates install from inside the app.

## Usage statistics

Builds made with a PostHog key send anonymous counts: a random install number, the Kadr version, the system and the interface language. No names, files or projects. It can be switched off in Kadr's Settings.

## Licences

The FFmpeg inside Kadr is built without GPL parts and is distributed under LGPL 2.1; its sources are inside the app, in `Kadr.app/Contents/Resources/FFmpeg` on a Mac and in the `FFmpeg` folder on Windows.
