{ pkgs ? import <nixpkgs> {} }:
pkgs.mkShell {
  packages = with pkgs; [
    python3
    tesseract
    ghostscript
    qpdf
    jbig2enc
    pngquant
    ollama # CPU default; swap for ollama-vulkan, ollama-rocm, or ollama-cuda (unfree)
  ];
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath [
    pkgs.stdenv.cc.cc.lib
    pkgs.zlib
  ];
}
