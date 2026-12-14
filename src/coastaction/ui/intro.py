"""A full-screen introduction that leads into the sampling workspace."""
from pathlib import Path
import streamlit as st

POSTER_NAME = "coastaction_intro_poster.png"
DEFAULT_VIDEO_NAME = "coastaction_intro_default.mp4"

INTRO_CSS = """<style>
[data-testid="stHeader"], [data-testid="stSidebar"] {visibility:hidden !important;}
.st-key-coast_intro_clip {position:fixed !important; inset:0 !important; width:100vw !important;
 height:100dvh !important; z-index:99990 !important; overflow:hidden !important; background:#021923;}
.st-key-coast_intro_clip::before {content:""; position:absolute; inset:-4%; z-index:0;
 background:#021923 url("/app/static/intro_backdrop.jpg") center / cover no-repeat;
 filter:blur(18px) brightness(.55);}
.st-key-coast_intro_clip [data-testid="stElementContainer"] {
 position:absolute !important; inset:0 !important; width:100% !important; height:100% !important; z-index:1;}
.st-key-coast_intro_clip video {position:absolute !important; inset:0 !important; width:100vw !important; height:100dvh !important;
 max-width:none !important; object-fit:contain !important;}
.st-key-coast_intro_clip video.coast-intro-backdrop {object-fit:cover !important; z-index:0 !important;
 filter:blur(18px) brightness(.55); transform:scale(1.04); pointer-events:none;}
.st-key-coast_intro_clip video::-webkit-media-controls {display:none !important;}
.coast-cinematic-shade {position:fixed; inset:0; z-index:99991; pointer-events:none;
 background:linear-gradient(0deg,rgba(0,17,26,.24),transparent 28%);}
.coast-cinematic-brand {position:fixed; z-index:99992; left:4.5vw; top:4.5vh; color:white;
 font-size:1.12rem; font-weight:750; letter-spacing:.015em; pointer-events:none;}
.coast-cinematic-brand span {color:#83e7dc; font-size:1.55rem; margin-right:.55rem;}
.st-key-open_coastaction {position:fixed !important; right:4.5vw; bottom:5vh; z-index:99993 !important; width:auto !important;}
.st-key-open_coastaction button {background:rgba(4,37,48,.6) !important; color:#fff !important;
 border:1px solid rgba(233,255,255,.65) !important; border-radius:999px !important;
 padding:.6rem 1.2rem !important; font-weight:650; backdrop-filter:blur(12px);}
@media(max-width:700px) {.st-key-open_coastaction {bottom:5vh;}}
</style>"""

# The button remains available if autoplay is blocked or the video cannot play.
# When playback completes, enter the same planner as the button.
INTRO_TRANSITION = """<script>
(() => {
  let attempts = 0;
  const attach = () => {
    const video = document.querySelector('.st-key-coast_intro_clip video');
    if (!video) {
      if (++attempts < 50) setTimeout(attach, 100);
      return;
    }
    if (video.dataset.coastEndHook) return;
    video.dataset.coastEndHook = '1';
    const container = document.querySelector('.st-key-coast_intro_clip');
    if (container && !container.querySelector('.coast-intro-backdrop')) {
      const backdrop = video.cloneNode(false);
      backdrop.className = 'coast-intro-backdrop';
      backdrop.removeAttribute('controls');
      backdrop.setAttribute('aria-hidden', 'true');
      backdrop.muted = true;
      backdrop.playsInline = true;
      container.appendChild(backdrop);
      const playBackdrop = () => {
        try { backdrop.currentTime = video.currentTime; } catch (_) {}
        backdrop.play().catch(() => {});
      };
      video.addEventListener('play', playBackdrop);
      video.addEventListener('pause', () => backdrop.pause());
      if (!video.paused) playBackdrop();
    }
    video.addEventListener('ended', () => {
      const open = document.querySelector('.st-key-open_coastaction button');
      if (open) open.click();
    }, {once: true});
  };
  attach();
})();
</script>"""


def _enter():
    st.session_state["coast_intro_complete"] = True


def render_intro(root: Path) -> bool:
    """Play the opening once; an on-screen button remains available to skip it."""
    assets = root / "assets"
    poster = assets / POSTER_NAME
    video = assets / DEFAULT_VIDEO_NAME
    if st.session_state.get("coast_intro_complete") or not (poster.is_file() or video.is_file()):
        return False
    st.markdown(INTRO_CSS,unsafe_allow_html=True)
    with st.container(key="coast_intro_clip"):
        if video.is_file():st.video(str(video),autoplay=True,muted=True,loop=False,
                                    alt="Illustrative introduction to coastal sampling.")
        else:st.image(str(poster),width="stretch",caption="Illustrative ocean scene")
    st.markdown('<div class="coast-cinematic-shade"></div>'
                '<div class="coast-cinematic-brand"><span>≋</span>CoastAction</div>',unsafe_allow_html=True)
    st.button("Enter the planner ↗",key="open_coastaction",on_click=_enter)
    if video.is_file():st.html(INTRO_TRANSITION,unsafe_allow_javascript=True)
    return True
