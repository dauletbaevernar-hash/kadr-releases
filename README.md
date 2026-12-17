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

## How it works

```mermaid
flowchart TB
    user(["Person"])
    ai(["AI app: Claude, Cursor, VS Code..."])

    subgraph app["kadr window (kadr-app, egui + wgpu)"]
        ui["Library, player, inspector, timeline"]
        play["Player: GPU preview, frame cache, pre-render"]
        side["Updater, crash reports, MCP setup"]
    end

    subgraph mcp["kadr-mcp (MCP server over stdio)"]
        tools["Tools: edit, render_frame, analysis, export"]
        guides["Editing guides as resources"]
    end

    subgraph core["kadr-core (no UI, no media)"]
        session["EditSession: batch of Commands, one undo step"]
        model["Project model: tracks, clips, keyframes, effects, masks"]
        extra["Expressions, templates, timelines, EDL and XML export"]
    end

    render["kadr-render: compositor (layers, effects, masks, text, transitions, CPU + GPU)"]
    media["kadr-media: FFmpeg decode and encode, audio mix, analysis, tracking, speech, person masks"]
    file[("my.kadr.json")]
    ffmpeg[["FFmpeg and ffprobe (bundled, LGPL)"]]

    user --> ui
    ai <-->|"JSON-RPC"| tools
    ui -->|"Command"| session
    tools -->|"Command"| session
    session --> model
    model <-->|"save and load"| file
    file -.->|"window and server follow the same file"| app
    file -.-> mcp
    model --> render
    play --> render
    tools -->|"render_frame"| render
    render --> media
    media --> ffmpeg
    play -->|"sound"| media
```

Every change, from a mouse drag or from the AI, is a `Command` that goes through `EditSession`. So the window and the AI can do the same things and share undo. The same compositor draws the player and the export, so the file matches what you saw.

How a frame reaches the screen and the export file:

```mermaid
flowchart LR
    src["Video, pictures, text, stickers"] --> dec["Decode (FFmpeg, hardware when there is one)"]
    dec --> fx["Effects, masks, keys (GPU first, CPU when needed)"]
    fx --> comp["Layers stacked: blend modes, mattes, 3D camera, transitions"]
    comp --> view["Player in the window"]
    comp --> enc["Encoder: VideoToolbox, NVENC, AMF, Quick Sync, Media Foundation or software"]
    aud["Audio: volume, EQ, crossfades, ducking"] --> enc
    enc --> out[("MP4, MOV, WebM, GIF...")]
```


## Usage statistics

Builds made with a PostHog key send anonymous counts: a random install number, the Kadr version, the system and the interface language. No names, files or projects. It can be switched off in Kadr's Settings.

## Licences

The FFmpeg inside Kadr is built without GPL parts and is distributed under LGPL 2.1; its sources are inside the app, in `Kadr.app/Contents/Resources/FFmpeg` on a Mac and in the `FFmpeg` folder on Windows.
