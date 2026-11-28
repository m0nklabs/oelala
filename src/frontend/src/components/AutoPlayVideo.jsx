import { useEffect, useRef, useState } from 'react'

/**
 * A muted looping video that only plays while it is actually on screen.
 *
 * Civitai-style behaviour: a grid can hold dozens of clips, and a video that
 * keeps decoding off-screen burns CPU/GPU and battery for something nobody is
 * looking at. Browsers do not pause a playing `<video>` for you when it scrolls
 * out of view, so this component watches it with an IntersectionObserver:
 *
 *  - entering the viewport starts playback (muted, so autoplay is allowed);
 *  - leaving it pauses;
 *  - nothing is downloaded before the first intersection (`preload="none"`,
 *    switched to `metadata` once it has been seen) so a long gallery does not
 *    pull every clip at once.
 *
 * `prefers-reduced-motion: reduce` disables autoplay entirely; the poster/first
 * frame still shows and the user can start it themselves.
 *
 * @param {object} props
 * @param {string} props.src - media URL
 * @param {string} [props.className]
 * @param {object} [props.style]
 * @param {string} [props.rootMargin] - widen to start slightly before entry; the
 *   default is 0 so playback begins exactly when the clip is on screen
 * @param {number} [props.threshold] - visible fraction that counts as "on screen"
 * @param {boolean} [props.controls]
 * @param {boolean} [props.muted] - defaults to true (browsers only autoplay muted)
 * @param {boolean} [props.loop]
 * @param {Function} [props.onLoadedMetadata]
 * @param {Function} [props.onError]
 */
export default function AutoPlayVideo({
  src,
  className,
  style,
  rootMargin = '0px',
  threshold = 0.01,
  controls = false,
  muted = true,
  loop = true,
  onLoadedMetadata,
  onError,
  ...rest
}) {
  const videoRef = useRef(null)
  const [hasBeenSeen, setHasBeenSeen] = useState(false)

  // Raising preload on an element that already deferred its load does not reliably restart
  // the resource-selection algorithm, so a reduced-motion user (who never triggers play())
  // kept seeing a blank thumbnail. Once the element is known to be on screen and the
  // preload attribute has been raised, ask it explicitly.
  useEffect(() => {
    if (!hasBeenSeen) return
    const node = videoRef.current
    if (node && node.preload !== 'none' && node.readyState === 0) node.load()
  }, [hasBeenSeen])

  useEffect(() => {
    const node = videoRef.current
    if (!node) return undefined

    const prefersReducedMotion =
      typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches

    if (typeof IntersectionObserver === 'undefined') {
      // Nothing can be gated without an observer: degrade to plain autoplay rather
      // than leaving a permanently blank box (preload would stay "none").
      setHasBeenSeen(true)
      if (!prefersReducedMotion) {
        const played = node.play()
        if (played && typeof played.catch === 'function') played.catch(() => {})
      }
      return undefined
    }

    const observer = new IntersectionObserver(
      (entries) => {
        // The spec batches one entry per rendering update; when the callback is
        // delayed (congested main thread, fast scroll) the batch can hold several,
        // and only the last one describes the current state.
        const entry = entries[entries.length - 1]
        if (!entry) return
        if (entry.isIntersecting) {
          setHasBeenSeen(true)
          if (prefersReducedMotion) return
          // Autoplay can still be refused; never let the promise reject loudly.
          const played = node.play()
          if (played && typeof played.catch === 'function') played.catch(() => {})
        } else if (!node.paused) {
          node.pause()
        }
      },
      { rootMargin, threshold }
    )

    observer.observe(node)
    return () => {
      observer.disconnect()
      if (!node.paused) node.pause()
    }
    // `src` is in the deps on purpose: when the same player is reused for a new
    // result (Output Panel keeps one panel per tool), React patches the existing
    // element's src and no intersection *change* happens, so the fresh clip would
    // sit paused. Re-observing fires the observer's initial callback, which
    // reports the element's current visibility and therefore starts playback.
  }, [src, rootMargin, threshold])

  return (
    <video
      ref={videoRef}
      src={src}
      className={className}
      style={style}
      muted={muted}
      loop={loop}
      playsInline
      controls={controls}
      autoPlay={false}
      preload={hasBeenSeen ? 'metadata' : 'none'}
      onLoadedMetadata={onLoadedMetadata}
      onError={onError}
      {...rest}
    />
  )
}
