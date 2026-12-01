"""Small, auditable course-protocol changes; no detector scoring changes."""
from pathlib import Path
import re
import subprocess

root=Path(__file__).resolve().parent/'AnomalyDINO'
p=root/'src/utils.py'
s=p.read_text(encoding='utf-8')
old='objects = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"]'
new='objects = ["candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"]'
s=s.replace(old,new)
if '# COURSE: matching dictionaries' not in s:
    s=s.replace('    return objects, object_anomalies, masking_default, rotation_default', '    # COURSE: matching dictionaries for the requested category subset.\n    object_anomalies = {o: object_anomalies[o] for o in objects}\n    return objects, object_anomalies, masking_default, rotation_default')
p.write_text(s,encoding='utf-8')
p=root/'src/detection.py'; s=p.read_text(encoding='utf-8')
if '# COURSE: exclude calibration' not in s:
    s=s.replace('    if n_ref_samples == -1:', '    # COURSE: exclude calibration (sorted first 20) before reference selection.\n    reference_pool = list_images(img_ref_folder)[20:]\n    if n_ref_samples == -1:')
    s=s.replace('img_ref_samples = list_images(img_ref_folder)', 'img_ref_samples = reference_pool')
    marker='    if len(img_ref_samples) == 0:'
    insert='''    import json
    manifest_dir = os.path.join(data_root, "_reference_manifests")
    os.makedirs(manifest_dir, exist_ok=True)
    with open(os.path.join(manifest_dir, f"{object_name}_{n_ref_samples}shot_seed{seed}.json"), "w") as f:
        json.dump({"references": img_ref_samples, "calibration": list_images(img_ref_folder)[:20]}, f, indent=2)

'''
    s=s.replace(marker,insert+marker)
    p.write_text(s,encoding='utf-8')
# OpenCV imread does not reliably support Windows non-ASCII filenames.
p=root/'src/detection.py'; s=p.read_text(encoding='utf-8')
s=re.sub(r'^    reference_pool = list_images\(img_ref_folder\)\[20:\].*$', '    reference_pool = list_images(img_ref_folder)[20:] if object_name in {"candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum"} else list_images(img_ref_folder)', s, flags=re.MULTILINE)
s=s.replace('os.path.join(data_root, "_reference_manifests")', 'os.path.join(data_root, object_name, "_reference_manifests")')
if 'def _read_rgb' not in s:
    s=s.replace('def run_anomaly_detection(', 'def _read_rgb(path):\n    return cv2.cvtColor(cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)\n\ndef run_anomaly_detection(')
    s=s.replace('cv2.cvtColor(cv2.imread(img_ref, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)', '_read_rgb(img_ref)')
    s=s.replace('cv2.cvtColor(cv2.imread(image_test_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)', '_read_rgb(image_test_path)')
p.write_text(s,encoding='utf-8')
p=root/'src/post_eval.py'; s=p.read_text(encoding='utf-8')
s=s.replace('        if os.path.exists(file_path):\n            file_paths.append(file_path)', '        if os.path.exists(file_path):\n            if os.path.normcase(file_path) not in {os.path.normcase(v) for v in file_paths}:\n                file_paths.append(file_path)')
p.write_text(s,encoding='utf-8')
patch=subprocess.check_output(['git','diff','--','src'],cwd=root)
(root.parent/'official_course_protocol.patch').write_bytes(patch)
print('Configured six categories, calibration exclusion, reference manifests; scoring unchanged.')
