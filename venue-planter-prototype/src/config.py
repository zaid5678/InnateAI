import os

OSM_OVERPASS_URL = os.getenv("OSM_OVERPASS_URL", "https://overpass-api.de/api/interpreter")
MAPILLARY_TOKEN = os.getenv("MAPILLARY_TOKEN", "")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "outputs")
ASSETS_DIR = os.getenv("ASSETS_DIR", "assets/products")
DOOR_HEIGHT_M = float(os.getenv("DOOR_HEIGHT_M", "2.1"))
