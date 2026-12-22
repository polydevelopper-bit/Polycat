# Polycat for Windows 8.1 (low-end PC build)

## Upload and build
1. Create an empty **public** repository on GitHub (Actions minutes are free there).
2. In this folder:

       git init -b main
       git add -A
       git commit -m "Windows 8.1 build"
       git remote add origin https://github.com/YOUR_NAME/Polycat.git
       git push -u origin main
       git tag win81-v1
       git push origin win81-v1

   Upload with git, not the website: the web page drops hidden folders such as
   `.github` and limits how many files you can add.
3. Watch the Actions tab. The zip appears under Releases when the run is green.
4. Unzip it anywhere and run `polycat.exe`.

## On the PC
- Windows 8.1 64-bit, fully updated (the C runtime comes from those updates).
- Update the Intel HD Graphics driver: the window draws with OpenGL 2.1 or newer.
  If OpenGL fails, Polycat restarts itself drawing in software; the log says why.
  The GPU draws the window only. Video, effects and export run on the CPU.
- To force the OpenGL window: in a Command Prompt run `set CONCAT_GPU=gpu` then `polycat.exe`.
  If the window is black or garbled, `set CONCAT_GPU=software` draws it on the CPU instead
  (slower). Check `echo %CONCAT_GPU%` is not left set to `software` by mistake.
- Edit in 1280x720 at 30 fps, preview at Half or Quarter, keep Scrub copies on.
  Close the browser while editing; 4 GB is tight.
- Leave the AI tools (captions, voices, cutout) for last: they are slow on 2 cores.

## Limits of this build
- Effects are drawn on the CPU. The shelf lists only the ones that can be:
  Adjust, Exposure, Contrast, Saturation, Warm, Cool, Noir, Mono, Vintage,
  Teal & Orange, Vignette, Gaussian Blur, Sharpen, Mirror, Pixelate, Chromatic
  Aberration, Flash, Glitch, Kaleidoscope, Halftone, Corona, Film Grain, Shake
  and Zoom Pulse. They are close to upstream's look, not identical. Blur and
  Pixelate sizes are in pixels, so they look larger at Quarter preview than
  in the export.
- Every transition moves on the CPU, by the nearest plain shape for the
  fancier ones.
- Encoding is x264 `veryfast`, on the CPU.
- Scrub copies are 360p, written on one thread at the lowest priority.
- Preview starts at Quarter.
- AV1 input files may not decode. H.264 is the safe choice.
- Not for Windows 7.

## Changes from upstream
`legacy` Cargo feature (OpenGL window, no Skia, no shared wgpu device), Rust's
`x86_64-win7-windows-msvc` target, FFmpeg + x264 built from source, one
workflow in place of upstream's. x264 makes the FFmpeg build GPL; keep your
repository public if you share the binaries.
