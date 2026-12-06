"""tinyvlm-data: generate the ShapeScenes dataset (fixed seed and splits from the brief).

tinyvlm-data --out-dir data
"""

from ..data.shapescenes import main

if __name__ == "__main__":
    main()
