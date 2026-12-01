# Venue Planter Prototype

Python-first prototype that discovers London venues, acquires frontage imagery, segments a client planter, and composites it onto the scene with shadows and QA gates.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## Run

```bash
streamlit run app/main.py
```

Or run the pipeline directly:

```bash
python -c "from src.pipeline import Pipeline; from src.discovery.providers import MockVenueProvider; from src.imagery.providers import MockImageProvider; import numpy as np, cv2; p=np.zeros((300,200,3),dtype=np.uint8); p[:]=(60,120,60); cv2.rectangle(p,(40,40),(160,260),(90,150,90),-1); pipe=Pipeline(MockVenueProvider(),MockImageProvider(),p); print(pipe.run(51.5,-0.12))"
```

Outputs are written to `outputs/`. See `design.md` for architecture.
