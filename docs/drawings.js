const reduce = matchMedia('(prefers-reduced-motion: reduce)')
const drawings = document.querySelectorAll('video.drawing')
const holdButton = document.createElement('button')
let playing, still

// Play the drawing nearest the middle of the screen. Let a reader choose
// between drawings in the same row by pointing at a link or focusing it.
function showDrawing(preferred) {
  if (still) return
  let next, nearest = Infinity
  for (const video of drawings) {
    const {top, bottom} = video.parentElement.getBoundingClientRect()
    if (bottom <= 0 || top >= innerHeight) continue
    const distance = video === preferred ? -1 : Math.abs(top + bottom - innerHeight)
    if (distance < nearest || (distance === nearest && video === playing)) {
      nearest = distance
      next = video
    }
  }
  if (next === playing) return
  playing?.pause()
  playing = next
  if (!next) return
  if (!next.src) next.src = next.dataset.src
  next.play().catch(() => {}) // Keep the poster if autoplay is blocked.
}

// Holding still brings the posters back.
function holdStill(hold) {
  still = hold
  holdButton.textContent = hold ? 'Play' : 'Pause'
  holdButton.ariaLabel = holdButton.textContent + ' the drawings'
  if (!hold) return showDrawing()
  playing = undefined
  for (const video of drawings) {
    if (!video.src) continue
    video.removeAttribute('src')
    video.load()
  }
}

const observer = new IntersectionObserver(() => showDrawing())
for (const video of drawings) {
  observer.observe(video.parentElement)
  const link = video.closest('a')
  link?.addEventListener('pointerenter', () => showDrawing(video))
  link?.addEventListener('focus', () => showDrawing(video))
}
if (drawings.length > 1) addEventListener('scroll', () => showDrawing(), {passive: true})

// The button stands after the credit at the foot of the page.
holdButton.style.cssText = 'background:none;border:0;border-radius:2px;padding:0;margin:0;font:inherit;color:inherit;text-decoration:underline;cursor:pointer'
holdButton.onclick = () => holdStill(!still)
document.querySelector('a[href="https://github.com/ijindal1"]').after(' · ', holdButton)
holdStill(reduce.matches || Boolean(navigator.connection?.saveData))
reduce.addEventListener('change', () => holdStill(reduce.matches))
