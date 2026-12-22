# Minerust for Android

The same game with a light renderer, a shorter render distance and touch
controls. Needs Android 9 (API 28) or newer, a 64-bit ARM processor and
Vulkan.

## Building

Requirements:

- the Android SDK with `platforms;android-36`, `build-tools;36.0.0` and
  `ndk;29.0.14206865`; its location in `ANDROID_HOME` or in
  `android/local.properties` (`sdk.dir=/path/to/Sdk`),
- a JDK 17 or newer (with `javac`, not only a runtime) in `JAVA_HOME`,
- the Rust target: `rustup target add aarch64-linux-android`.

```sh
cd android
./gradlew assembleRelease
adb install -r app/build/outputs/apk/release/app-release.apk
```

Gradle runs cargo itself. For an emulator, add its ABI (and the Rust target
`x86_64-linux-android`): `./gradlew assembleRelease -Pabis=arm64-v8a,x86_64`.

The APK is signed with the local debug key, which is enough to install it by
hand. Publishing it needs a key of your own (`signingConfig` in
`app/build.gradle`).

`adb logcat -s minerust` shows the game's log.

## Differences from the PC version

| | PC | Android |
|---|---|---|
| Render distance | 4–32 chunks, default 32 | 4–12 chunks, default 6 |
| Scene passes | depth prepass, opaque, water, post-processing | one |
| Shadows, GI, reflections, god rays, TAA, bloom, auto exposure | yes | none |
| Distance fog | yes, can be turned off | none |
| FPS counter | F3 overlay | always in the top left corner |
| Culling | GPU, with Hi-Z occlusion | CPU, frustum and face direction |
| Block textures | colour and PBR maps | colour |
| Resolution | native | at most 900 lines, scaled up |

This is the `mobile` cargo feature. `cargo run --release --features mobile`
runs the light renderer on a PC, which is handy when working on it.

## Controls

| | |
|---|---|
| Left thumb | move; push past the rim to sprint |
| Drag anywhere else | look around |
| Tap | place a block |
| Hold | mine the block under the crosshair |
| Arrow up / arrow down button | jump / sneak (toggle) |
| Four squares | inventory; tap outside the panel to close it, hold a slot to take half |
| Pause button, system back button | pause menu |

The world is saved when the game goes to the background.

## Layout

- `native/lib.rs`: entry point; unpacks assets, sets up folders and logging.
- `app/`: manifest, icon and the small Java activity (full screen).
- `../src/app/scene/mobile.rs`, `../src/shaders/mobile/`: the light renderer.
- `../src/app/touch.rs`, `../src/app/lifecycle.rs`: touch input; hiding and
  showing the app.
