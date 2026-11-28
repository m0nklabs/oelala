### Changed

- Videos now play only while they are on screen. New `AutoPlayVideo` component plays a clip when it
  enters the viewport, pauses it when it scrolls out, and keeps `preload="none"` until it has been
  seen so a long gallery does not download every clip. `prefers-reduced-motion` disables the
  autoplay entirely.
- The My Media grid previously latched visibility once (`observer.disconnect()` on first entry), so
  every clip that had ever been shown kept decoding off-screen; Output Panel had plain
  `autoPlay loop`.

- The Output Panel keeps its sound (`muted={false}`): it is the "fresh result" surface and the
  panel could autoplay with audio before. Where a browser refuses audible autoplay the rejected
  `play()` is swallowed and the visible controls take over.
