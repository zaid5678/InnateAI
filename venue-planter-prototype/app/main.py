import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import streamlit as st
import cv2
import numpy as np
import pandas as pd
from src.discovery.providers import OSMProvider, MockVenueProvider
from src.imagery.providers import MapillaryProvider, MockImageProvider
from src.config import MAPILLARY_TOKEN
from src.pipeline import Pipeline

st.title("Venue Planter Prototype")

vp = OSMProvider() if MAPILLARY_TOKEN else MockVenueProvider()
venues = vp.discover(51.5074, -0.1278)
if not venues:
    vp = MockVenueProvider()
    venues = vp.discover(51.5074, -0.1278)
st.map(pd.DataFrame({"lat": [v.lat for v in venues], "lon": [v.lon for v in venues]}))

planter = np.zeros((300, 200, 3), dtype=np.uint8)
planter[:] = (60, 120, 60)
cv2.rectangle(planter, (40, 40), (160, 260), (90, 150, 90), -1)

if st.button("Run pipeline"):
    try:
        if not venues:
            vp = MockVenueProvider()
            venues = vp.discover(51.5074, -0.1278)
        ip = MapillaryProvider() if MAPILLARY_TOKEN else MockImageProvider()
        pipe = Pipeline(vp, ip, planter, output_dir="outputs")
        results = pipe.run(51.5074, -0.1278, max_venues=3)
        st.write("venues:", len(venues), "results:", len(results))
        if not results:
            st.warning("No venues passed QA.")
        for r in results:
            st.write(r.venue_id, r.qa_status, r.qa_reasons)
            c1, c2 = st.columns(2)
            c1.image(r.before_path, caption="before")
            c2.image(r.after_path, caption="after")
    except Exception as e:
        st.exception(e)
