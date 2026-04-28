"""
ASC Demo Backend — Flask
Matin Huseyngulu | VGTU 2025

Run:
    pip install flask flask-cors
    python app.py

Then open demo.html in browser (or just go to http://localhost:5000)
"""

import os, io, json, time, tempfile
import numpy as np
import torch
import librosa
import soundfile as sf
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from transformers import ASTFeatureExtractor, ASTForAudioClassification

# ── Try to import chromadb for RAG ──────────────────────────────
try:
    import chromadb
    CHROMA_OK = True
except ImportError:
    CHROMA_OK = False
    print("[WARN] chromadb not installed — RAG mode disabled. Run: pip install chromadb")

app = Flask(__name__, static_folder='.')
CORS(app)

# ── Config ───────────────────────────────────────────────────────
MODEL_DIR    = 'ast_IS'          # fine-tuned model directory
PRETRAINED   = 'MIT/ast-finetuned-audioset-10-10-0.4593'
CHROMA_PATH  = './chroma_esc50'
SR           = 16000
WINDOW_SEC   = 7.0
OVERLAP_SEC  = 5.25
STEP_SEC     = WINDOW_SEC - OVERLAP_SEC
MAJORITY_K   = 5
DEVICE       = 'cuda' if torch.cuda.is_available() else 'cpu'

# ── Load model ───────────────────────────────────────────────────
print(f"[ASC] Loading model from: {MODEL_DIR if Path(MODEL_DIR).exists() else PRETRAINED}")
src = MODEL_DIR if Path(MODEL_DIR).exists() else PRETRAINED

fe    = ASTFeatureExtractor.from_pretrained(src)
model = ASTForAudioClassification.from_pretrained(src).to(DEVICE).eval()

id2label = model.config.id2label
label2id = model.config.label2id
print(f"[ASC] Model ready — {len(id2label)} classes — device: {DEVICE.upper()}")

# ── Load ChromaDB for RAG ────────────────────────────────────────
col = None
if CHROMA_OK and Path(CHROMA_PATH).exists():
    try:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        col    = client.get_collection('esc50_embeddings')
        print(f"[RAG] ChromaDB ready — {col.count()} embeddings")
    except Exception as e:
        print(f"[RAG] ChromaDB load failed: {e}")
else:
    print("[RAG] No ChromaDB found — run notebook cell 17 first to build knowledge base")


# ── Helpers ──────────────────────────────────────────────────────
def load_audio_bytes(file_bytes: bytes) -> np.ndarray:
    """Load audio from bytes, resample to 16 kHz mono."""
    with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        wav, _ = librosa.load(tmp_path, sr=SR, mono=True)
    finally:
        os.unlink(tmp_path)
    return wav.astype(np.float32)


@torch.no_grad()
def classify_wav(wav: np.ndarray) -> dict:
    """Supervised Softmax classification."""
    t0   = time.perf_counter()
    inp  = fe(wav, sampling_rate=SR, return_tensors='pt')['input_values'].to(DEVICE)
    logits = model(inp).logits
    probs  = torch.softmax(logits, dim=-1).squeeze().cpu().numpy()
    top3_idx = np.argsort(probs)[::-1][:3]
    lat = (time.perf_counter() - t0) * 1000
    return {
        'label':      id2label[int(top3_idx[0])],
        'confidence': float(probs[top3_idx[0]]),
        'top3': [{'label': id2label[int(i)], 'score': float(probs[i])} for i in top3_idx],
        'latency_ms': round(lat, 1),
    }


@torch.no_grad()
def get_embedding(wav: np.ndarray) -> np.ndarray:
    """Extract 768-dim embedding via mean pooling of last hidden state."""
    inp = fe(wav, sampling_rate=SR, return_tensors='pt')['input_values'].to(DEVICE)
    out = model(**{'input_values': inp}, output_hidden_states=True)
    return out.hidden_states[-1].mean(dim=1).squeeze().cpu().numpy()


def rag_classify(wav: np.ndarray, k: int = 7) -> dict:
    """RAG: embed → cosine search → weighted majority vote."""
    if col is None:
        return {'label': '(RAG unavailable)', 'confidence': 0.0,
                'votes': {}, 'neighbors': [], 'error': 'no_knowledge_base'}
    emb     = get_embedding(wav)
    results = col.query(query_embeddings=[emb.tolist()], n_results=k)
    neighbors = [
        {'label': m['label'], 'similarity': round(1.0 - d, 4)}
        for m, d in zip(results['metadatas'][0], results['distances'][0])
    ]
    votes = {}
    for n in neighbors:
        votes[n['label']] = votes.get(n['label'], 0.0) + n['similarity']
    total     = sum(votes.values())
    predicted = max(votes, key=votes.get)
    conf      = votes[predicted] / total if total > 0 else 0.0
    return {
        'label':      predicted,
        'confidence': round(conf, 4),
        'votes':      {k_: round(v/total, 4) for k_,v in sorted(
                           votes.items(), key=lambda x:-x[1])[:5]},
        'neighbors':  neighbors,
    }


def majority_smooth(labels, K=MAJORITY_K):
    out = list(labels)
    for i in range(len(labels)):
        lo, hi = max(0, i-K//2), min(len(labels), i+K//2+1)
        win    = labels[lo:hi]
        out[i] = max(set(win), key=win.count)
    return out


def merge_segments(raw):
    if not raw: return []
    merged, cur = [], raw[0].copy()
    for seg in raw[1:]:
        if seg['label'] == cur['label']:
            cur['end'] = seg['end']
            if seg['confidence'] > cur['confidence']:
                cur['confidence'] = seg['confidence']
        else:
            merged.append(cur); cur = seg.copy()
    merged.append(cur)
    return merged


# ── Routes ───────────────────────────────────────────────────────

@app.route('/')
def index():
    return send_from_directory('.', 'demo.html')


@app.route('/api/status')
def status():
    return jsonify({
        'model':      src,
        'classes':    len(id2label),
        'device':     DEVICE.upper(),
        'rag_ready':  col is not None,
        'kb_size':    col.count() if col else 0,
    })


RESULTS_DIR = Path('thesis_results')

@app.route('/api/results/summary')
def results_summary():
    """Return all JSON metrics + CSV tables from thesis_results/"""
    out = {}

    for fname in ['supervised_metrics.json', 'rag_metrics.json', 'comparison.json']:
        fpath = RESULTS_DIR / fname
        if fpath.exists():
            with open(fpath) as f:
                out[fname.replace('.json','')] = json.load(f)

    for fname in ['training_log.csv', 'thesis_summary.csv',
                  'rag_k_sensitivity.csv', 'classification_report.txt']:
        fpath = RESULTS_DIR / fname
        if fpath.exists():
            out[fname.replace('.csv','').replace('.txt','')] = open(fpath).read()

    return jsonify(out)


@app.route('/api/results/image/<name>')
def results_image(name):
    """Serve PNG figures from thesis_results/"""
    allowed = {
        'training_curves.png', 'confusion_matrix.png',
        'supervised_vs_rag.png', 'rag_k_sensitivity.png',
        'timeline_comparison.png'
    }
    if name not in allowed:
        return 'Not found', 404
    fpath = RESULTS_DIR / name
    if not fpath.exists():
        return 'Not generated yet', 404
    from flask import send_file
    return send_file(str(fpath), mimetype='image/png')


@app.route('/api/classify', methods=['POST'])
def classify():
    """
    POST /api/classify
    Body: multipart/form-data  { audio: <file>, mode: "supervised"|"rag" }
    Returns: JSON classification result
    """
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file'}), 400

    file_bytes = request.files['audio'].read()
    mode       = request.form.get('mode', 'supervised')

    try:
        wav = load_audio_bytes(file_bytes)
    except Exception as e:
        return jsonify({'error': f'Audio decode failed: {e}'}), 400

    # Use first 10 seconds only for single-clip classification
    wav_clip = wav[:SR * 10]

    if mode == 'rag':
        result = rag_classify(wav_clip)
        result['mode'] = 'rag'
    else:
        result = classify_wav(wav_clip)
        result['mode'] = 'supervised'

    return jsonify(result)


@app.route('/api/scan', methods=['POST'])
def scan():
    """
    POST /api/scan — Server-Sent Events (SSE) streaming
    Body: multipart/form-data  { audio: <file>, mode: "supervised"|"rag" }

    Streams one JSON event per window as it is classified:
      data: {"type":"window", "idx":0, "total":12, "start":0.0, "end":7.0,
              "label":"dog", "confidence":0.94, "pct":8}
      ...
      data: {"type":"done", "segments":[...merged...], "duration":30.2, "n_windows":12}
    """
    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file'}), 400

    file_bytes = request.files['audio'].read()
    mode       = request.form.get('mode', 'supervised')

    try:
        wav = load_audio_bytes(file_bytes)
    except Exception as e:
        return jsonify({'error': f'Audio decode failed: {e}'}), 400

    dur    = len(wav) / SR
    step_s = int(STEP_SEC   * SR)
    win_s  = int(WINDOW_SEC * SR)
    n_win  = max(1, int((len(wav) - win_s) / step_s) + 1)

    def generate():
        raw_segs = []

        for i in range(n_win):
            s0  = i * step_s
            seg = wav[s0: s0 + win_s]
            if len(seg) < win_s:
                seg = np.pad(seg, (0, win_s - len(seg)))

            t0_s = round(s0 / SR, 2)
            t1_s = round(min(t0_s + WINDOW_SEC, dur), 2)

            if mode == 'rag':
                res   = rag_classify(seg)
                label = res['label']
                conf  = res['confidence']
                neighbors = res.get('neighbors', [])[:3]
            else:
                res   = classify_wav(seg)
                label = res['label']
                conf  = res['confidence']
                neighbors = [{'label': r['label'], 'similarity': round(r['score'], 4)}
                             for r in res.get('top3', [])[:3]]

            raw_segs.append({'start': t0_s, 'end': t1_s,
                             'label': label, 'confidence': round(conf, 4)})

            pct  = round((i + 1) / n_win * 100)
            event = json.dumps({
                'type':       'window',
                'idx':        i,
                'total':      n_win,
                'start':      t0_s,
                'end':        t1_s,
                'label':      label,
                'confidence': round(conf, 4),
                'neighbors':  neighbors,
                'pct':        pct,
            })
            yield f'data: {event}\n\n'

        # Final: smooth + merge, then send done event
        smoothed = majority_smooth([s['label'] for s in raw_segs])
        for seg, lbl in zip(raw_segs, smoothed):
            seg['label'] = lbl
        merged = merge_segments(raw_segs)

        done = json.dumps({
            'type':      'done',
            'segments':  merged,
            'duration':  round(dur, 2),
            'n_windows': n_win,
            'mode':      mode,
        })
        yield f'data: {done}\n\n'

    return app.response_class(
        generate(),
        mimetype='text/event-stream',
        headers={
            'Cache-Control':   'no-cache',
            'X-Accel-Buffering': 'no',
        }
    )


if __name__ == '__main__':
    print(f"\n{'='*55}")
    print(f"  ASC Demo Backend — Matin Huseyngulu | VGTU 2025")
    print(f"{'='*55}")
    print(f"  Open in browser: http://localhost:5000")
    print(f"  API status:      http://localhost:5000/api/status")
    print(f"{'='*55}\n")
    app.run(host='0.0.0.0', port=5000, debug=False)
