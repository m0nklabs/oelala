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
  // Set only on the reduced-motion path, where play() is never called and therefore
  // nothing else resumes the deferred load.
  const [needsMetadataLoad, setNeedsMetadataLoad] = useState(false)
  const userPausedRef = useRef(false)
  // Counted, not flagged: the browser delivers the `pause` event asynchronously, so a
  // flag set around node.pause() is already cleared by the time the handler runs.
  const pendingProgrammaticPausesRef = useRef(0)

  // Raising preload on an element that already deferred its load does not reliably restart
  // the resource-selection algorithm, so a reduced-motion user (who never triggers play())
  // kept seeing a blank thumbnail. Once the element is on screen and preload has been raised,
  // ask it explicitly — but ONLY on that path: calling load() after play() aborts the pending
  // playback (readyState is still 0 at that moment), which left the clip paused on first view.
  useEffect(() => {
    if (!needsMetadataLoad) return
    const node = videoRef.current
    if (node && node.preload !== 'none') node.load()
  }, [needsMetadataLoad])

  useEffect(() => {
    const node = videoRef.current
    if (!node) return undefined

    // A new src means a new clip: the previous clip's reduced-motion load flag and any
    // pause the user made on it must not carry over, or the replacement never starts.
    setNeedsMetadataLoad(false)
    userPausedRef.current = false

    const prefersReducedMotion =
      typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches

    if (typeof IntersectionObserver === 'undefined') {
      // Nothing can be gated without an observer: degrade to plain autoplay rather
      // than leaving a permanently blank box (preload would stay "none").
      setHasBeenSeen(true)
      if (prefersReducedMotion) setNeedsMetadataLoad(true)
      else if (!userPausedRef.current) {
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
          if (prefersReducedMotion) {
            // No play() on this path, so nothing else resumes the deferred load.
            setNeedsMetadataLoad(true)
            return
          }
          // A pause the user chose must survive scrolling away and back.
          if (userPausedRef.current) return
          // Autoplay can still be refused; never let the promise reject loudly.
          const played = node.play()
          if (played && typeof played.catch === 'function') played.catch(() => {})
        } else if (!node.paused) {
          pendingProgrammaticPausesRef.current += 1
          node.pause()
        }
      },
      { rootMargin, threshold }
    )

    observer.observe(node)
    return () => {
      observer.disconnect()
      if (!node.paused) {
        pendingProgrammaticPausesRef.current += 1
        node.pause()
      }
    }
    // `src` is in the deps on purpose: when the same player is reused for a new
    // result (Output Panel keeps one panel per tool), React patches the existing
    // element's src and no intersection *change* happens, so the fresh clip would
    // sit paused. Re-observing fires the observer's initial callback, which
    // reports the element's current visibility and therefore starts playback.
  }, [src, rootMargin, threshold])

  // A pause the user made with the controls must not be overridden when the clip scrolls back
  // into view; our own pause (leaving the viewport) must not count as a user pause.
  const handlePause = () => {
    // One pending programmatic pause is consumed by the event it caused; anything else is
    // the user pressing pause.
    if (pendingProgrammaticPausesRef.current > 0) {
      pendingProgrammaticPausesRef.current -= 1
      return
    }
    userPausedRef.current = true
  }
  const handlePlay = () => {
    userPausedRef.current = false
  }

  return (
    <video
      onPause={handlePause}
      onPlay={handlePlay}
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
