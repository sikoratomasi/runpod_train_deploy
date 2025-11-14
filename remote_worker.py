from flask import Flask, request, jsonify, send_file
import os, threading, time, yaml, math, zipfile, shutil, json, subprocess, sys
from pathlib import Path
from datetime import datetime
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / 'uploads'
DATASET_DIR = BASE_DIR / 'dataset'
RUNS_DIR = BASE_DIR / 'runs_remote'
STATE_FILE = BASE_DIR / 'training_state.json'

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = str(UPLOAD_DIR)
app.config['DATASET_FOLDER'] = str(DATASET_DIR)
app.config['RUNS_FOLDER'] = str(RUNS_DIR)
app.config['STATE_FILE'] = str(STATE_FILE)

training_state = {
    'running': False,
    'current_epoch': 0,
    'total_epochs': 0,
    'progress': 0,
    'status': 'idle',
    'log': [],
    'results_path': None,
    'best_model_path': None,
    'error': None,
    'dataset_ready': False,
    'stop_requested': False,
}

config = {
    'epochs': 10,
    'imgsz': 640,
    'batch': 16,
    'device': '0',
    'patience': 50,
    'save_period': 10,
    'model': 'yolov8m-obb.pt',
    'optimizer': 'auto',
    'lr0': 0.01,
    'workers': 8,
}

# ------------ helpers ------------

def runs_root() -> Path:
    p = RUNS_DIR / 'train'
    p.mkdir(parents=True, exist_ok=True)
    return p

def save_training_state():
    try:
        state = {
            'current_epoch': training_state.get('current_epoch', 0),
            'total_epochs': training_state.get('total_epochs', 0),
            'progress': training_state.get('progress', 0),
            'status': training_state.get('status', 'idle'),
            'log': training_state.get('log', [])[-50:],
            'results_path': training_state.get('results_path'),
            'best_model_path': training_state.get('best_model_path'),
            'dataset_ready': training_state.get('dataset_ready', False),
            'running': training_state.get('running', False),
            'error': training_state.get('error'),
        }
        with open(STATE_FILE, 'w', encoding='utf-8') as f:
            json.dump(state, f)
    except Exception as e:
        print('Error saving state:', e, flush=True)

def log_message(msg, show_in_ui=True):
    ts = time.strftime('%H:%M:%S')
    if show_in_ui:
        training_state['log'].append(f"[{ts}] {msg}")
        training_state['log'] = training_state['log'][-100:]
    print(f"[{ts}] {msg}", flush=True)
    save_training_state()

def safe_extract_zip(zip_path, extract_to):
    try:
        log_message("Extracting ZIP...", True)
        with zipfile.ZipFile(zip_path, 'r') as z:
            for name in z.namelist():
                if name.startswith('/') or '..' in name:
                    raise Exception(f"Invalid path in ZIP: {name}")
            z.extractall(extract_to)
        log_message("✓ ZIP extracted", True)
        return True, None
    except zipfile.BadZipFile:
        return False, "Invalid ZIP file"
    except Exception as e:
        return False, f"Extraction error: {e}"

def find_dataset_root(base: Path) -> Path:
    base = Path(base)
    if (base/'images').exists() and (base/'labels').exists():
        return base
    for d in base.iterdir():
        if d.is_dir() and (d/'images').exists() and (d/'labels').exists():
            return d
    for d in base.rglob('images'):
        if (d.parent/'labels').exists():
            return d.parent
    return base

def validate_dataset_structure(dataset: Path):
    log_message("Validating dataset...", True)
    images = dataset/'images'
    labels = dataset/'labels'
    if not images.exists():
        return False, "Missing 'images' directory"
    if not labels.exists():
        return False, "Missing 'labels' directory"
    ti, tl = images/'train', labels/'train'
    if not ti.exists():
        files = list(images.glob('*.jpg')) + list(images.glob('*.png'))
        if files:
            ti.mkdir(exist_ok=True)
            for p in files:
                shutil.move(str(p), str(ti/p.name))
        else:
            return False, "No training images found"
    if not tl.exists():
        files = list(labels.glob('*.txt'))
        if files:
            tl.mkdir(exist_ok=True)
            for p in files:
                shutil.move(str(p), str(tl/p.name))
        else:
            return False, "No training labels found"
    if not any(ti.iterdir()):
        return False, "No images in train folder"
    if not list(tl.glob('*.txt')):
        return False, "No labels in train folder"
    log_message("✓ Dataset is OK", True)
    return True, None

def create_data_yaml(dataset: Path):
    try:
        dataset = Path(dataset)
        yaml_path = dataset/'data.yaml'
        classes_file = dataset/'classes.txt'
        log_message("Creating data.yaml...", True)

        names = {}
        if classes_file.exists():
            with open(classes_file,'r',encoding='utf-8') as f:
                lines=[ln.strip() for ln in f if ln.strip()]
                for i,line in enumerate(lines):
                    if ':' in line:
                        idx,name = line.split(':',1)
                        names[int(idx.strip())]=name.strip()
                    else:
                        names[i]=line
        else:
            label_files = list((dataset/'labels'/'train').glob('*.txt'))
            max_cls = 0
            for fp in label_files[:10]:
                with open(fp,'r',encoding='utf-8') as f:
                    for ln in f:
                        parts = ln.strip().split()
                        if parts:
                            try:
                                max_cls = max(max_cls,int(parts[0]))
                            except Exception:
                                pass
            names = {i:f'class_{i}' for i in range(max_cls+1)}
            with open(classes_file,'w',encoding='utf-8') as f:
                for i,n in names.items():
                    f.write(f"{i}: {n}\n")

        val_exists = (dataset/'images'/'val').exists()
        data = {
            'path': str(dataset.absolute()).replace('\\','/'),
            'train': 'images/train',
            'val': 'images/val' if val_exists else 'images/train',
            'task': 'obb',
            'names': names
        }
        with open(yaml_path,'w',encoding='utf-8') as f:
            yaml.safe_dump(data,f,sort_keys=False,allow_unicode=True)
        log_message(f"✓ data.yaml ready ({len(names)} classes)", True)
        return True, data
    except Exception as e:
        log_message(f"✗ data.yaml error: {e}", True)
        return False, None

def convert_obb_labels(dataset: Path):
    try:
        log_message("Checking label format...", True)
        dirs = [dataset/'labels'/'train', dataset/'labels'/'val']
        converted = 0
        for d in dirs:
            if not d.exists():
                continue
            for txt in d.glob('*.txt'):
                if txt.stat().st_size==0:
                    continue
                needs=False
                out=[]
                with open(txt,'r',encoding='utf-8') as f:
                    for line in f:
                        p=line.strip().split()
                        if not p:
                            continue
                        if len(p)==9:
                            out.append(line.strip())
                        elif len(p)==6:
                            needs=True
                            cls=p[0]
                            cx,cy,w,h=map(float,p[1:5])
                            ang=float(p[5])
                            if abs(ang)>2*math.pi:
                                ang=math.radians(ang)
                            c,s=math.cos(ang),math.sin(ang)
                            hw,hh=w/2,h/2
                            corners=[
                                (cx + (-hw*c - -hh*s), cy + (-hw*s + -hh*c)),
                                (cx + ( hw*c - -hh*s), cy + ( hw*s + -hh*c)),
                                (cx + ( hw*c -  hh*s), cy + ( hw*s +  hh*c)),
                                (cx + (-hw*c -  hh*s), cy + (-hw*s +  hh*c)),
                            ]
                            corners=[(max(0,min(1,x)),max(0,min(1,y))) for x,y in corners]
                            flat=" ".join(f"{v:.6f}" for xy in corners for v in xy)
                            out.append(f"{cls} {flat}")
                        else:
                            out.append(line.strip())
                if needs:
                    with open(txt,'w',encoding='utf-8') as f:
                        f.write("\n".join(out)+"\n")
                    converted+=1
        log_message(
            f"✓ Converted {converted} label files" if converted else "✓ Labels OK",
            True
        )
        return True
    except Exception as e:
        log_message(f"✗ Label conversion error: {e}", True)
        return False

def prepare_dataset_from_dir(dataset_dir: Path):
    """
    Prepare dataset assuming files are already present in dataset_dir.
    (Used by /api/dataset/finalize and by the legacy ZIP upload flow.)
    """
    try:
        training_state['log'] = []
        log_message("="*30, True)
        log_message("Preparing dataset (remote)...", True)
        log_message("="*30, True)

        root = find_dataset_root(dataset_dir)
        ok, err = validate_dataset_structure(root)
        if not ok:
            return False, err

        ok, _ = create_data_yaml(root)
        if not ok:
            return False, "Failed to create data.yaml"

        if not convert_obb_labels(root):
            return False, "Failed to convert labels"

        for cache in root.rglob('*.cache'):
            try:
                cache.unlink()
            except Exception:
                pass

        log_message("="*30, True)
        log_message("✓ Dataset ready (remote)!", True)
        log_message("="*30, True)
        training_state['dataset_ready'] = True
        save_training_state()
        return True, str(root)
    except Exception as e:
        log_message(f"✗ Preparation error (remote): {e}", True)
        return False, str(e)

def prepare_dataset_from_zip(zip_path: str):
    """
    Legacy: prepare dataset from a ZIP file (used only by /api/upload_dataset).
    """
    try:
        training_state['log']=[]
        log_message("="*30, True)
        log_message("Preparing dataset (remote, ZIP)...", True)
        log_message("="*30, True)

        if DATASET_DIR.exists():
            shutil.rmtree(DATASET_DIR)
        DATASET_DIR.mkdir(exist_ok=True)

        ok, err = safe_extract_zip(zip_path, DATASET_DIR)
        if not ok:
            return False, err

        return prepare_dataset_from_dir(DATASET_DIR)
    except Exception as e:
        log_message(f"✗ Preparation error (remote ZIP): {e}", True)
        return False, str(e)

# --------- training thread ----------

def train_yolo_thread(dataset_path: Path):
    try:
        training_state['running']=True
        training_state['status']='training'
        training_state['stop_requested']=False
        save_training_state()

        # Lazy install ultralytics (and deps) if missing
        try:
            from ultralytics import YOLO
        except ImportError:
            log_message("[remote] ultralytics not found, installing...", True)
            try:
                subprocess.check_call([
                    sys.executable, "-m", "pip", "install",
                    "ultralytics",
                    "opencv-python-headless<5"
                ])
                log_message("[remote] ultralytics installed.", True)
                from ultralytics import YOLO
            except Exception as e:
                training_state['status'] = 'error'
                training_state['error'] = f"Failed to install ultralytics: {e}"
                log_message(f"✗ Failed to install ultralytics: {e}", True)
                save_training_state()
                return

        dataset_path = Path(dataset_path).absolute()
        data_yaml = dataset_path/'data.yaml'

        project_path = runs_root()
        run_name = f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        results_dir = (project_path/run_name).absolute()

        model = YOLO(config['model'])
        training_state['total_epochs'] = config['epochs']

        def on_epoch_end(trainer):
            epoch = trainer.epoch + 1
            training_state['current_epoch']=epoch
            training_state['progress']=int((epoch/config['epochs'])*100)
            save_training_state()
            if training_state['stop_requested']:
                log_message("⚠ Stopping training...", True)
                raise KeyboardInterrupt()
            if epoch % 5 == 0 or epoch == 1:
                log_message(
                    f"Epoch {epoch}/{config['epochs']} ({training_state['progress']}%)",
                    True
                )

        model.add_callback("on_train_epoch_end", on_epoch_end)

        device = config['device']
        if str(device).lower()=='cpu':
            device='cpu'
        elif str(device).isdigit():
            device=int(device)

        model.train(
            data=str(data_yaml),
            epochs=config['epochs'],
            imgsz=config['imgsz'],
            batch=config['batch'],
            device=device,
            patience=config['patience'],
            save_period=config['save_period'],
            optimizer=config['optimizer'],
            lr0=config['lr0'],
            workers=config['workers'],
            project=str(project_path),
            name=run_name,
            pretrained=True,
            verbose=False
        )

        best = (results_dir/'weights'/'best.pt').absolute()
        if best.exists():
            training_state['results_path'] = str(results_dir)
            training_state['best_model_path'] = str(best)
            training_state['status'] = 'completed'
            training_state['progress'] = 100
            try:
                with open(results_dir/'training_config.json','w',encoding='utf-8') as f:
                    json.dump(config,f,indent=2)
            except Exception:
                pass
            log_message("✓ Training completed (remote)!", True)
        else:
            raise Exception("Training finished but best.pt not found")

    except KeyboardInterrupt:
        training_state['status']='stopped'
        log_message("⚠ Training stopped by user (remote)", True)
    except Exception as e:
        training_state['status']='error'
        training_state['error']=str(e)
        log_message(f"✗ ERROR (remote): {e}", True)
    finally:
        training_state['running']=False
        training_state['stop_requested']=False
        save_training_state()

# ------------ API routes ------------

@app.route('/api/ping')
def ping():
    return jsonify({'status':'ok','message':'remote worker alive'})

# ---------- NEW: split dataset upload endpoints ----------

@app.route('/api/dataset/init', methods=['POST'])
def dataset_init():
    if training_state['running']:
        return jsonify({'status':'error','message':'Training is running.'}), 400

    # reset dataset + flags
    training_state['dataset_ready'] = False
    training_state['results_path'] = None
    training_state['best_model_path'] = None
    training_state['error'] = None
    training_state['log'] = []

    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    log_message("[remote] Dataset init: cleared DATASET_DIR", True)
    return jsonify({'status':'success'})

@app.route('/api/dataset/upload_file', methods=['POST'])
def dataset_upload_file():
    if training_state['running']:
        return jsonify({'status':'error','message':'Training is running.'}), 400

    rel_path = request.form.get('rel_path')
    f = request.files.get('file')

    if not rel_path or not f:
        return jsonify({'status':'error','message':'rel_path and file are required'}), 400

    rel_path = rel_path.strip().lstrip('/').replace('\\', '/')
    dest = DATASET_DIR / rel_path

    dest.parent.mkdir(parents=True, exist_ok=True)
    f.save(dest)

    return jsonify({'status':'success'})

@app.route('/api/dataset/finalize', methods=['POST'])
def dataset_finalize():
    if training_state['running']:
        return jsonify({'status':'error','message':'Training is running.'}), 400
    if not DATASET_DIR.exists():
        return jsonify({'status':'error','message':'No dataset uploaded'}), 400

    ok, msg = prepare_dataset_from_dir(DATASET_DIR)
    if not ok:
        return jsonify({'status':'error','message':msg,'log':training_state['log']}), 400

    root = find_dataset_root(DATASET_DIR)
    return jsonify({'status':'success','dataset_root': str(root)})

# ---------- Legacy: single ZIP upload (debug only) ----------

@app.route('/api/upload_dataset', methods=['POST'])
def upload_dataset_zip():
    if training_state['running']:
        return jsonify({'status':'error','message':'Training is running.'})
    f = request.files.get('file')
    if not f or not f.filename.endswith('.zip'):
        return jsonify({'status':'error','message':'ZIP file required'})
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    path = UPLOAD_DIR / 'dataset.zip'
    f.save(path)
    ok, msg = prepare_dataset_from_zip(str(path))
    if not ok:
        return jsonify({'status':'error','message':msg,'log':training_state['log']})
    return jsonify({'status':'success','message':'Dataset prepared','log':training_state['log']})

# ---------- Training control ----------

@app.route('/api/config', methods=['POST'])
def set_config():
    data = request.json or {}
    config.update(data)
    return jsonify({'status':'success','config':config})

@app.route('/api/start_training', methods=['POST'])
def start_training():
    if training_state['running']:
        return jsonify({'status':'error','message':'Already running'})
    if not training_state['dataset_ready']:
        return jsonify({'status':'error','message':'Dataset not ready'})
    training_state['current_epoch']=0
    training_state['progress']=0
    training_state['error']=None
    training_state['log']=[]

    root = find_dataset_root(DATASET_DIR)
    threading.Thread(target=train_yolo_thread, args=(root,), daemon=True).start()
    return jsonify({'status':'success','message':'Training started (remote)'})

@app.route('/api/stop', methods=['POST'])
def stop():
    if not training_state['running']:
        return jsonify({'status':'error','message':'Not running'})
    training_state['stop_requested'] = True
    log_message("Stop requested (remote)...", True)
    return jsonify({'status':'success'})

@app.route('/api/status')
def status():
    return jsonify(training_state)

# ---------- Results & artifacts ----------

@app.route('/api/results')
def results():
    if not training_state['results_path']:
        return jsonify({'status':'error','message':'No results'})
    rdir = Path(training_state['results_path'])
    if not rdir.exists():
        return jsonify({'status':'error','message':'Results dir missing'})
    result_images = []
    for name in ['results.png','confusion_matrix.png','F1_curve.png','PR_curve.png']:
        if (rdir/name).exists():
            result_images.append(name)
    return jsonify({'status':'success','result_images':result_images})

@app.route('/api/artifacts.zip')
def artifacts_zip():
    if not training_state['results_path']:
        return jsonify({'status':'error','message':'No results'}), 400
    rdir = Path(training_state['results_path'])
    if not rdir.exists():
        return jsonify({'status':'error','message':'Results dir missing'}), 400

    zip_path = rdir.parent / f"{rdir.name}_artifacts.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
        for root_dir, _, files in os.walk(rdir):
            for f_name in files:
                full = Path(root_dir) / f_name
                rel = full.relative_to(rdir.parent)
                z.write(full, rel)

    return send_file(str(zip_path), as_attachment=True, download_name=zip_path.name)

# ---------- main ----------

if __name__ == '__main__':
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    runs_root()
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
