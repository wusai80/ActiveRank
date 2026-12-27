from pathlib import Path
import mmqa_fusion_v16 as assets
assets.OUT=Path(__file__).resolve().parents[1]/'outputs/mmqa-fresh30-pool-20261203'
assets.fetch_images()
