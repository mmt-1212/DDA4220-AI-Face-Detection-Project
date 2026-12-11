"""Run the verified full-data extractor with this experiment's local paths."""
from pathlib import Path
import sys

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parents[1]/'source'))
from face_detection.extract_features import main


if __name__=='__main__':
    arguments=sys.argv[1:]
    sys.argv=[sys.argv[0],'--multilayer','--device','mps','--batch-size','16',
        '--workers','0','--threads','4','--out-root',str(OUT),
        '--data-root',str(OUT.parents[3]/'midterm/01期中数据集'),
        '--weights-dir',str(OUT.parents[3]/'AI-Face-FairnessBench/weights/univfd'),*arguments]
    main()
