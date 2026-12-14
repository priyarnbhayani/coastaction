"""Quiet ocean motion and an optional decorative footer."""
import streamlit as st

OCEAN_BACKGROUND = '''<video class="coast-background-video" autoplay muted loop playsinline preload="auto" aria-hidden="true">
<source src="/app/static/ocean_ambient.mp4" type="video/mp4"></video><div class="coast-background-tint" aria-hidden="true"></div>'''

DOLPHIN = '''<div class="coast-footer" aria-hidden="true">
<div class="coast-dolphin-track"><img class="coast-dolphin" src="/app/static/coast_dolphin.png" alt=""></div>
<svg class="coast-water" viewBox="0 0 1440 70" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
  <defs><linearGradient id="coast-water-glow" x1="0" y1="0" x2="0" y2="1">
    <stop stop-color="#a6dcd9" stop-opacity=".38"/><stop offset="1" stop-color="#c1e9e1" stop-opacity=".12"/>
  </linearGradient></defs>
  <path d="M0 25 C120 1 240 48 360 25 S600 1 720 25 S960 48 1080 25 S1320 1 1440 25 V70 H0Z" fill="url(#coast-water-glow)"/>
  <path d="M0 25 C120 1 240 48 360 25 S600 1 720 25 S960 48 1080 25 S1320 1 1440 25" fill="none" stroke="#73bdbb" stroke-opacity=".6" stroke-width="2"/>
</svg></div>'''


def render_background():
    st.html(OCEAN_BACKGROUND)


def render_dolphin():
    st.markdown(DOLPHIN,unsafe_allow_html=True)
