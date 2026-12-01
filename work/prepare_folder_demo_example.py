"""Extract the minimal documented example from the already prepared VisA split."""
from pathlib import Path
import shutil
import zipfile

from baseline import selections

BASE = Path(__file__).resolve().parent
OUT = BASE.parent/"outputs"
DATA = BASE/"data/VisA_pytorch/1cls"
example = BASE/"folder_demo_example"
normal, refs = selections(DATA,"cashew",1,0)
test = [DATA/"cashew/test/good/006.JPG", DATA/"cashew/test/bad/000.JPG"]
for group, paths in [("references",refs),("calibration",normal),("queries",test)]:
    dest=example/group
    dest.mkdir(parents=True,exist_ok=True)
    for path in paths:
        shutil.copyfile(path,dest/path.name)
archive = OUT/"project2_folder_demo_example.zip"
with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as bundle:
    for path in sorted(example.rglob("*.JPG")):
        bundle.write(path,path.relative_to(example).as_posix())
    bundle.writestr("README.txt","VisA cashew example: 1 reference, 20 calibration images, 2 queries.\n"
        "VisA by Yang Zou, Jongheon Jeong, Latha Pemula, Dongqing Zhang and Onkar Dabeer.\n"
        "The inputs are original dataset images organized by usage for this demo.\n"
        "Source: https://github.com/amazon-science/spot-diff\n"
        "License: https://creativecommons.org/licenses/by/4.0/\n"
        "The application, DINOv2 weights and Python/CUDA dependencies are obtained separately.\n")
with zipfile.ZipFile(archive) as bundle:
    assert bundle.testzip() is None and len(bundle.namelist())==24
