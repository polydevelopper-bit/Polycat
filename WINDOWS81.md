# Concat for Windows 8.1 (low-end PC build)

## Upload and build
1. Create an empty **public** repository on GitHub (Actions minutes are free there).
2. In this folder:

       git init -b main
       git add -A
       git commit -m "Windows 8.1 build"
       git remote add origin https://github.com/YOUR_NAME/concat-win81.git
       git push -u origin main
       git tag win81-v1
       git push origin win81-v1

   Upload with git, not the website: the web page drops hidden folders such as
   `.github` and limits how many files you can add.
3. Watch the Actions tab. The zip appears under Releases when the run is green.
4. Unzip it anywhere and run `concat.exe`.

## On the PC
- Windows 8.1 64-bit, fully updated (the C runtime comes from those updates).
- Update the Intel HD Graphics driver: the window draws with OpenGL.
- If the window is black or garbled, run `set CONCAT_GPU=software` then `concat.exe`.
- Edit in 1280x720 at 30 fps, preview at Half or Quarter, keep Scrub copies on.
  Close the browser while editing; 4 GB is tight.
- Leave the AI tools (captions, voices, cutout) for last: they are slow on 2 cores.

## Limits of this build
- **GPU effects and filters do not show, in preview or export.** They are
  shaders that upstream runs on Direct3D 12. Cuts, titles, masks, fades,
  wipes and the built-in CPU transitions are what to rely on.
- Encoding is x264 `veryfast`, on the CPU.
- AV1 input files may not decode. H.264 is the safe choice.
- Not for Windows 7.

## Changes from upstream
`legacy` Cargo feature (OpenGL window, no Skia, no shared wgpu device), Rust's
`x86_64-win7-windows-msvc` target, FFmpeg + x264 built from source, one
workflow in place of upstream's. x264 makes the FFmpeg build GPL; keep your
repository public if you share the binaries.
