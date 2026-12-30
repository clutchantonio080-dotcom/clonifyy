CLONIFY

BUILD (easy way, nothing to install)
1. Make a free GitHub account and a new repository.
2. Upload everything in this folder, including the hidden .github folder
   (GitHub Desktop is the simplest way to keep it).
3. Open the Actions tab, wait for "Build Clonify" to finish, download Clonify-VST3.

BUILD (on your PC: needs Visual Studio 2022 with C++, CMake, Git)
   cmake -B build -A x64
   cmake --build build --config Release

INSTALL
Copy Clonify.vst3 to C:\Program Files\Common Files\VST3
In FL Studio: Options > Manage plugins > Find installed plugins.

USE
1. Put Clonify on the mixer channel of your vocal or beat.
2. Drop a song on it.
3. Press play and let about 20 seconds of YOUR audio run.
"RELEARN MY TRACK" redoes the match.
